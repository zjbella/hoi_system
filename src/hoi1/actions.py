from __future__ import annotations

import torch

from typing import Dict, Tuple, List
from typing_extensions import override

from active_adaptation.utils.symmetry import SymmetryTransform, joint_space_symmetry

from tensordict import TensorDictBase

from active_adaptation.envs.mdp.actions.joint import JointPosition
from active_adaptation.envs.mdp.actions import ActionV2


class RestartJointPosition(JointPosition):
    """Hold the current joints on the one blank tick of a reference restart.

    The usual frame-zero reset and every subsequent learned action are
    unchanged. This adapter reads the actual joint state, no future action.
    """

    @override
    def process_action(self, action):
        if action is None:
            return
        starting = self.env.episode_length_buf.flatten() == 0
        middle = self.env.command_manager.time_step_offset < 0
        mask = (starting & middle)[:, None]
        measured = self.asset.data.joint_pos[:, self.joint_ids]
        hold = (measured - self.default_joint_pos) / self.action_scaling
        self.applied_action.copy_(torch.where(mask, hold, self.applied_action))
        self.action_queue.copy_(
            torch.where(mask[:, :, None], hold[:, None, :], self.action_queue)
        )
        super().process_action(torch.where(mask, hold, action))


class MimicJointPosition(JointPosition):
    def __init__(
        self,
        action_scaling: Dict[str, float] = 0.5,
        mimic: Dict[str, tuple[str, float, float]] | None = None,
        max_delay: int = 2,
        alpha_range: Tuple[float, float] = (0.5, 1.0),
        track_pos_target_bounds: bool = False,
    ):
        super().__init__(
            action_scaling=action_scaling,
            max_delay=max_delay,
            alpha_range=alpha_range,
            track_pos_target_bounds=track_pos_target_bounds,
        )

        self.mimic = dict(mimic or {})

    @override
    def _initialize(self, env):
        super()._initialize(env)

        mimic_names = list(self.mimic)
        driver_names = [driver for driver, _, _ in self.mimic.values()]

        mimic_joint_ids = [self.asset.joint_names.index(name) for name in mimic_names]
        self._mimic_joint_ids = torch.tensor(
            mimic_joint_ids, device=self.device, dtype=torch.long
        )

        # Drivers must be part of the controlled (action) joints.
        try:
            driver_action_idx = [self.joint_names.index(name) for name in driver_names]
        except ValueError as exc:
            raise ValueError(
                "Mimic mapping references a driver joint that is not in the action-controlled joint list. "
                "Make sure `action_scaling` excludes only the mimic joints and includes the driver joints.\n"
                f"drivers={driver_names}\n"
                f"action_joint_names={self.joint_names}"
            ) from exc
        self._driver_action_idx = torch.tensor(
            driver_action_idx, device=self.device, dtype=torch.long
        )
        self._all_joint_ids = torch.cat([self.joint_ids, self._mimic_joint_ids], dim=0)

        self._mimic_multipliers = torch.tensor(
            [m for _, m, _ in self.mimic.values()], device=self.device, dtype=torch.float32
        )
        self._mimic_offsets = torch.tensor(
            [o for _, _, o in self.mimic.values()], device=self.device, dtype=torch.float32
        )

    @override
    def apply_action(self, substep: int):
        self.applied_action.lerp_(self.action_queue[:, 0], self.alpha)
        self.action_queue = self.action_queue.roll(-1, dims=1)

        drive_targets = self.default_joint_pos + self.applied_action * self.action_scaling
        driver_targets = drive_targets[:, self._driver_action_idx]
        mimic_targets = driver_targets * self._mimic_multipliers + self._mimic_offsets
        all_targets = torch.cat([drive_targets, mimic_targets], dim=1)
        self.asset.set_joint_position_target(all_targets, joint_ids=self._all_joint_ids)

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        return joint_space_symmetry(self.asset, self.joint_names)


class BiDexHands(ActionV2):
    """Continuous bimanual hand controller with one action per hand.

    Each scalar action linearly interpolates that hand's driver joints between
    ``open_command`` and ``close_command``:

    ``alpha = (action * action_scaling).clamp(0, 1)``
    ``target = open + alpha * (close - open)``

    Mimic joints are handled by the asset / URDF.
    """

    def __init__(
        self,
        left_joint_names: List[str],
        right_joint_names: List[str],
        action_scaling: float = 0.5,
        open_command: Dict[str, float] | None = None,
        close_command: Dict[str, float] | None = None,
    ):
        super().__init__()
        self.left_joint_names = list(left_joint_names)
        self.right_joint_names = list(right_joint_names)
        self.action_scaling = float(action_scaling)
        self.open_command = dict(open_command or {})
        self.close_command = dict(close_command or {})

    @override
    def _initialize(self, env):
        super()._initialize(env)

        self.left_joint_ids = torch.tensor(
            self.asset.find_joints(self.left_joint_names, preserve_order=True)[0],
            device=self.device,
            dtype=torch.long,
        )
        self.right_joint_ids = torch.tensor(
            self.asset.find_joints(self.right_joint_names, preserve_order=True)[0],
            device=self.device,
            dtype=torch.long,
        )

        self.left_open, self.left_close = self._resolve_hand_commands(
            self.left_joint_names, self.left_joint_ids
        )
        self.right_open, self.right_close = self._resolve_hand_commands(
            self.right_joint_names, self.right_joint_ids
        )

        with torch.device(self.device):
            self.action_buf = torch.zeros(self.num_envs, 4, self.action_dim)
            self.applied_action = torch.zeros(self.num_envs, self.action_dim)

    def _resolve_hand_commands(
        self,
        joint_names: List[str],
        joint_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        open_targets = self.asset.data.default_joint_pos[0, joint_ids].clone()
        close_targets = self.asset.data.joint_pos_limits[0, joint_ids, 1].clone()

        for i, name in enumerate(joint_names):
            if name in self.open_command:
                open_targets[i] = self.open_command[name]
            if name in self.close_command:
                close_targets[i] = self.close_command[name]

        return open_targets, close_targets

    @property
    def action_dim(self):
        return 2

    @override
    def reset(self, env_ids: torch.Tensor, tensordict: TensorDictBase):
        self.action_buf[env_ids] = 0.0
        self.applied_action[env_ids] = 0.0

    @override
    def process_action(self, action: torch.Tensor | None):
        if action is None:
            action = torch.ones(self.num_envs, self.action_dim, device=self.device)
        self.action_buf = self.action_buf.roll(1, dims=1)
        self.action_buf[:, 0] = action
        self.applied_action = action

    @override
    def apply_action(self, substep: int):
        alpha = (self.applied_action * self.action_scaling).clamp(0.0, 1.0)
        left_targets = self.left_open + alpha[:, 0:1] * (self.left_close - self.left_open)
        right_targets = self.right_open + alpha[:, 1:2] * (self.right_close - self.right_open)
        self.asset.set_joint_position_target(left_targets, joint_ids=self.left_joint_ids)
        self.asset.set_joint_position_target(right_targets, joint_ids=self.right_joint_ids)

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        # [left, right] -> [right, left] under sagittal reflection.
        return SymmetryTransform(torch.tensor([1, 0]), torch.ones(2))
