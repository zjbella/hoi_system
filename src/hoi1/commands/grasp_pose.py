from __future__ import annotations

from typing_extensions import override
from collections.abc import Sequence

import torch
from tensordict import TensorDictBase

from active_adaptation.envs.mdp import CommandV2

from .data import MotionLoader


class GraspPose(CommandV2):
    """Dummy command that freezes robot and object at the grasp pose for visualization.

    The grasp pose is the per-clip frame where the object starts moving
    (:attr:`MotionLoader.object_motion_start_step`).
    """

    def __init__(
        self,
        motion_path: str,
        anchor_body_name: str = "pelvis",
        object_name: str = "object",
    ) -> None:
        super().__init__()
        self.motion_path = motion_path
        self.anchor_body_name = anchor_body_name
        self.object_name = object_name

    @override
    def _initialize(self, env):
        super()._initialize(env)
        self.robot = self.env.scene.entities["robot"]
        print(self.robot.joint_names); breakpoint()
        self.object = self.env.scene.entities.get(self.object_name, None)
        self.motion = MotionLoader(self.motion_path, device=self.device)
        self.clip_ids = self.motion.sample_clips(self.num_envs)
        self.anchor_index = self.robot.body_names.index(self.anchor_body_name)
        self.is_standing_env = torch.zeros(self.num_envs, 1, dtype=torch.bool, device=self.device)

    def _apply_grasp_pose(self, env_ids: Sequence[int] | torch.Tensor) -> None:
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

        clip_ids = self.clip_ids[env_ids]
        time_steps = self.motion.object_motion_start_step[clip_ids]
        frame_idx = self.motion.frame_indices(clip_ids, time_steps)
        origins = self.env.scene.env_origins[env_ids]
        n = env_ids.numel()

        root_pos = self.motion._body_pos_w[frame_idx, self.anchor_index] + origins
        root_quat = self.motion._body_quat_w[frame_idx, self.anchor_index]
        joint_pos = self.motion.joint_pos[frame_idx]
        zero_vel = torch.zeros(n, 3, device=self.device)
        zero_joint_vel = torch.zeros_like(joint_pos)

        self.robot.write_root_state_to_sim(
            torch.cat([root_pos, root_quat, zero_vel, zero_vel], dim=-1),
            env_ids=env_ids,
        )
        self.robot.write_joint_state_to_sim(
            joint_pos,
            zero_joint_vel,
            env_ids=env_ids,
        )

        if self.object is not None:
            obj_pos = self.motion.object_pos_w[frame_idx] + origins
            obj_quat = self.motion.object_quat_w[frame_idx]
            self.object.write_root_state_to_sim(
                torch.cat([obj_pos, obj_quat, zero_vel, zero_vel], dim=-1),
                env_ids=env_ids,
            )

    @override
    def reset(self, env_ids: torch.Tensor, tensordict: TensorDictBase) -> None:
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self.clip_ids[env_ids] = self.motion.sample_clips(env_ids.numel())
        self._apply_grasp_pose(env_ids)

    @override
    def pre_step(self, substep: int) -> None:
        # Hold the grasp pose every substep so physics/actions cannot drift it.
        self._apply_grasp_pose(torch.arange(self.num_envs, device=self.device))

    @property
    def command(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, 1, device=self.device)

    @override
    def sync_state(self) -> None:
        pass

    @override
    def update(self) -> None:
        pass
