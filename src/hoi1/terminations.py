from __future__ import annotations

import os
import torch
from .hand_request import freedom
from typing import TYPE_CHECKING, Union
from typing_extensions import override

from tensordict import TensorDictBase

from active_adaptation.envs.mdp.terminations.base import TerminationV2
from active_adaptation.envs.utils import find_sensor_bodies
from active_adaptation.utils.math import axis_angle_from_quat, quat_conjugate, quat_mul, quat_rotate_inverse


if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.sensors import ContactSensor as IsaacContactSensor
    from mjlab.sensors import ContactSensor as MujocoContactSensor
    from hoi1.commands import HoiCommands

    ContactSensor = Union[IsaacContactSensor, MujocoContactSensor]


class bad_anchor_pos(TerminationV2["HoiCommands"]):
    def __init__(self, threshold: float, min_steps: int = 50):
        super().__init__()
        self.threshold = float(threshold)
        self.min_steps = int(min_steps)

    @override
    def compute(self, termination: torch.Tensor) -> torch.Tensor:
        err = torch.norm(self.command_manager.anchor_pos_w - self.command_manager.robot_anchor_pos_w, dim=-1, keepdim=True)
        long_enough = self.env.episode_length_buf > self.min_steps
        return (err > self.threshold + .30 * freedom(self.command_manager)) & long_enough.reshape(self.num_envs, 1)


class bad_anchor_ori(TerminationV2["HoiCommands"]):
    def __init__(self, threshold: float, min_steps: int = 50):
        super().__init__()
        self.threshold = float(threshold)
        self.min_steps = int(min_steps)

    @override
    def _initialize(self, env):
        super()._initialize(env)
        self._gravity_vec_w = torch.tensor([[0.0, 0.0, -1.0]], device=self.device)

    @override
    def compute(self, termination: torch.Tensor) -> torch.Tensor:
        g = self._gravity_vec_w.expand(self.num_envs, 3)
        motion_g_b = quat_rotate_inverse(self.command_manager.anchor_quat_w, g)
        robot_g_b = quat_rotate_inverse(self.command_manager.robot_anchor_quat_w, g)
        dz = (motion_g_b[:, 2] - robot_g_b[:, 2]).abs().reshape(self.num_envs, 1)
        long_enough = self.env.episode_length_buf > self.min_steps
        return (dz > self.threshold) & long_enough.reshape(self.num_envs, 1)


class bad_body_pos(TerminationV2["HoiCommands"]):
    def __init__(self, body_names:list[str], threshold:float, min_steps: int = 50):
        super().__init__()
        self.body_names = body_names
        self.threshold = float(threshold)
        self.min_steps = int(min_steps)
    
    @override
    def _initialize(self, env):
        super()._initialize(env)
        self.motion_body_indices = [self.command_manager.motion_body_names.index(name) for name in self.body_names]
        self.motion_body_indices = torch.tensor(self.motion_body_indices, device=self.device)
        self.body_indices = self.command_manager.robot.find_bodies(self.body_names, preserve_order=True)[0]
        self.body_indices = torch.tensor(self.body_indices, device=self.device)
    
    @override
    def compute(self, termination:torch.Tensor) -> torch.Tensor:
        err = torch.norm(
            self.command_manager.body_pos_w[:, self.motion_body_indices] - self.command_manager.robot_body_pos_w[:, self.body_indices],
            dim=-1,
        )
        long_enough = self.env.episode_length_buf > self.min_steps
        return (torch.any(err > self.threshold + .35 * freedom(self.command_manager), dim=-1, keepdim=True)) & long_enough.reshape(self.num_envs, 1)


class bad_object_pos(TerminationV2["HoiCommands"]):
    def __init__(self, threshold: float, min_steps: int = 50):
        super().__init__()
        self.threshold = float(threshold)
        self.min_steps = int(min_steps)

    @override
    def compute(self, termination: torch.Tensor) -> torch.Tensor:
        err = torch.norm(self.command_manager.ref_obj_pos_w - self.command_manager.obj_pos_w, dim=-1, keepdim=True)
        long_enough = self.env.episode_length_buf > self.min_steps
        return (err > self.threshold + .30 * freedom(self.command_manager)) & long_enough.reshape(self.num_envs, 1)


class bad_object_ori(TerminationV2["HoiCommands"]):
    def __init__(self, threshold: float, min_steps: int = 50):
        super().__init__()
        self.threshold = float(threshold)
        self.min_steps = int(min_steps)

    @override
    def _initialize(self, env):
        super()._initialize(env)
        self._gravity_vec_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).reshape(1, 3)

    @override
    def compute(self, termination: torch.Tensor) -> torch.Tensor:
        g = self._gravity_vec_w.expand(self.num_envs, -1)
        ref_g_b = quat_rotate_inverse(self.command_manager.ref_obj_quat_w, g)
        obj_g_b = quat_rotate_inverse(self.command_manager.obj_quat_w, g)
        dz = (ref_g_b[:, 2] - obj_g_b[:, 2]).abs().reshape(self.num_envs, 1)
        long_enough = self.env.episode_length_buf > self.min_steps
        return (dz > self.threshold) & long_enough.reshape(self.num_envs, 1)


class bad_contact(TerminationV2["HoiCommands"]):
    def __init__(
        self,
        sensor_name: str,
        hand_body_names: list[str],
        max_lost_frames: int,
        table_only: bool = False,
        threshold: float = 1.0,
    ):
        super().__init__()
        self.sensor_name = sensor_name
        self.hand_body_names = hand_body_names
        self.max_lost_frames = int(max_lost_frames)
        self.table_only = table_only
        self.threshold = float(threshold)
    
    @override
    def _initialize(self, env):
        super()._initialize(env)
        self.sensor: ContactSensor = self.env.scene.sensors[self.sensor_name]
        self.sensor_body_indices, self.body_names = find_sensor_bodies(
            self.command_manager.robot, self.sensor, self.hand_body_names
        )
        self.sensor_body_indices = torch.tensor(self.sensor_body_indices, device=self.device)
        self.motion_body_indices = [self.command_manager.motion_body_names.index(name) for name in self.body_names]
        self.motion_body_indices = torch.tensor(self.motion_body_indices, device=self.device)
        self.lost_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.contact_seen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    @override
    def reset(self, env_ids: torch.Tensor, tensordict: TensorDictBase) -> None:
        self.lost_counter[env_ids] = 0
        self.contact_seen[env_ids] = False

    @override
    def pre_step(self, substep: int) -> None:
        if substep == 0:
            self.contact_seen.zero_()

    @override
    def post_step(self, substep):
        if self.table_only:
            if self.env.backend != "isaac":
                raise ValueError("table_only requires filtered Isaac hand sensors")
            forces = torch.stack([sensor.data.force_matrix_w[:, 0, 0]
                                  for sensor in self.command_manager.hand_request.sensors], 1)
        elif self.env.backend == "isaac":
            forces = self.sensor.data.net_forces_w[:, self.sensor_body_indices]
        else:
            forces = self.sensor.data.force[:, self.sensor_body_indices]
        any_contact = (forces.norm(dim=-1) > self.threshold).any(dim=-1)
        self.contact_seen|= any_contact

    @override
    def compute(self, termination: torch.Tensor) -> torch.Tensor:
        ref_label = self.command_manager.ref_contact_label[:, self.motion_body_indices]
        any_expected = (ref_label > 0).any(dim=-1)

        fusion = getattr(self.command_manager, "contact_fusion", None)
        if fusion is not None:
            host = fusion.bank.sample_for_reference(self.command_manager.clip_ids)
            _, weight, _ = fusion.contact_waypoint(host)
            # Allow acquisition through the host pre-contact window. Keep the
            # normal loss-of-contact check for the subsequent transport phase.
            approaching = self.command_manager.time_steps <= fusion.bank.reference_window_end[host]
            any_expected = any_expected & ~((weight > 0) & approaching)

        hand = getattr(self.command_manager,"hand_request",None)
        if hand is not None:
            # A contact labels cannot terminate a B attempt. Stability and task bounds remain.
            any_expected &= hand.host == hand.choice
            if self.table_only:
                # The first active label often precedes the requested event by
                # more than the lost-contact budget. Allow the robot to reach it.
                any_expected &= hand.phase() >= 0
        lost = any_expected & ~self.contact_seen
        self.lost_counter[lost] += 1
        self.lost_counter[~lost] = 0
        return (self.lost_counter >= self.max_lost_frames).reshape(self.num_envs, 1)


class goal_success(TerminationV2["HoiCommands"]):
    """Terminate once the fixed sparse object/root target is reached."""

    def __init__(
        self,
        object_pos_threshold: float,
        object_ori_threshold: float,
        root_pos_threshold: float,
        root_ori_threshold: float,
    ):
        super().__init__()
        self.object_pos_threshold = float(object_pos_threshold)
        self.object_ori_threshold = float(object_ori_threshold)
        self.root_pos_threshold = float(root_pos_threshold)
        self.root_ori_threshold = float(root_ori_threshold)

    @staticmethod
    def _quat_error(desired: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
        return axis_angle_from_quat(quat_mul(desired, quat_conjugate(actual))).norm(dim=-1)

    @override
    def compute(self, termination: torch.Tensor) -> torch.Tensor:
        target = self.command_manager.goal_target
        object_pos = (target.object_pos_w - self.command_manager.obj_pos_w).norm(dim=-1)
        object_ori = self._quat_error(target.object_quat_w, self.command_manager.obj_quat_w)
        # root_pos = (target.root_pos_w - self.command_manager.robot_anchor_pos_w).norm(dim=-1)
        # root_ori = self._quat_error(target.root_quat_w, self.command_manager.robot_anchor_quat_w)
        return (
            (object_pos <= self.object_pos_threshold)
            & (object_ori <= self.object_ori_threshold)
            # & (root_pos <= self.root_pos_threshold)
            # & (root_ori <= self.root_ori_threshold)
        ).reshape(self.num_envs, 1)


class bad_motion_body_pos_z_only(TerminationV2["HoiCommands"]):
    def __init__(self, env, body_names:list[str] ,threshold: float):
        super().__init__(env)
        self.threshold = float(threshold)
        self.debug = os.environ.get("HOI_DEBUG_Z_TERM", "0") == "1"
        self._debug_printed = False
    
    @override
    def compute(self, termination: torch.Tensor) -> torch.Tensor:
        ref_z = self.command_manager.body_pos_w[:, self.command_manager.motion_body_indices, -1]
        sim_z = self.command_manager.robot_body_pos_w[:, self.command_manager.body_indices, -1]
        error = torch.abs(ref_z - sim_z)
        done = torch.any(error > self.threshold, dim=-1, keepdim=True)

        if self.debug and not self._debug_printed and done.any():
            env_id = done.squeeze(-1).nonzero(as_tuple=False)[0].item()
            time_step = self.command_manager.time_steps[env_id].item()
            print("[HOI_DEBUG_Z_TERM] bad_motion_body_pos_z_only triggered")
            print(f"[HOI_DEBUG_Z_TERM] env_id={env_id}, time_step={time_step}, threshold={self.threshold}")
            ref_z_cpu = ref_z[env_id].detach().cpu().tolist()
            sim_z_cpu = sim_z[env_id].detach().cpu().tolist()
            error_cpu = error[env_id].detach().cpu().tolist()
            for name, ref, sim, err in zip(self.body_names, ref_z_cpu, sim_z_cpu, error_cpu, strict=True):
                print(
                    f"[HOI_DEBUG_Z_TERM] {name}: "
                    f"ref_z={ref:.4f}, sim_z={sim:.4f}, error_z={err:.4f}"
                )
            self._debug_printed = True

        return done
