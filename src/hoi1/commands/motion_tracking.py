from __future__ import annotations

from typing_extensions import override
from collections.abc import Sequence

import torch
from tensordict import TensorDictBase

from active_adaptation.envs.mdp import CommandV2
from active_adaptation.utils.math import (
    axis_angle_from_quat,
    quat_conjugate,
    quat_mul,
)
from active_adaptation.utils.symmetry import SymmetryTransform
from hoi1.goals import GoalTarget, extract_goal_from_motion_frame, is_valid_goal_frame,extract_goal_target

from .data import MotionLoader


def _quat_error_magnitude(q_des: torch.Tensor, q_act: torch.Tensor) -> torch.Tensor:
    q_rel = quat_mul(q_des, quat_conjugate(q_act))
    return axis_angle_from_quat(q_rel).norm(dim=-1)


class HoiCommands(CommandV2):
    def __init__(
        self,
        motion_path: str,
        anchor_body_name: str,
        body_names: list[str],
        future_offsets: list[int],
        rsi: bool,
        object_name: str = "object",
        physics: str = "legacy",
        symmetry_augmentation: bool = False,
        object_up_axis: str = "y_up",
        reference_reset: bool = False,
        raw_sequence: bool = False,
        horizon_multiplier: float = 1.0,
        # 1.0 for teacher,stu1,stu2 and stu3 ; 
        # time_remaining obs use the max length ,so it should keep the same
    ) -> None:
        super().__init__()
        self.reference_reset = reference_reset
        self.raw_sequence = raw_sequence
        self.physics = physics
        self.motion_path = motion_path
        self.anchor_body_name = anchor_body_name
        self.body_names_expr = body_names
        self.future_offsets_cfg = future_offsets
        self.rsi = rsi
        self.object_name = object_name
        self.symmetry_augmentation = bool(symmetry_augmentation)
        self.object_up_axis = object_up_axis
        self.horizon_multiplier = float(horizon_multiplier)

    @override
    def _initialize(self, env):
        super()._initialize(env)
        self.metrics: dict[str, torch.Tensor] = {}
        self.robot = self.env.scene.entities["robot"]
        self.object = self.env.scene.entities.get(self.object_name, None)
        # isaac sets mass with CPU tensor
        if self.object is not None and self.env.backend == "isaac":
            from ..mass_profile import configure
            configure(self.object.root_physx_view, self.physics)

        self.motion = MotionLoader(
            self.motion_path,
            device=self.device,
            symmetry_augmentation=self.symmetry_augmentation,
            object_up_axis=self.object_up_axis,
        )
        self.goal_target: GoalTarget | None = None
        # Motion dataset and backend-native body orders can differ.
        self.motion_anchor_index = self.motion.body_names.index(self.anchor_body_name)
        self.robot_anchor_index = self.robot.body_names.index(self.anchor_body_name)

        self.body_indices, self.body_names = self.robot.find_bodies(
            self.body_names_expr, preserve_order=True
        )
        self.body_indices = torch.tensor(self.body_indices, device=self.device)

        self.motion_body_names = self.motion.body_names
        self.motion_body_indices = [self.motion.body_names.index(name) for name in self.body_names_expr]
        self.motion_body_indices = torch.tensor(self.motion_body_indices, device=self.device)

        # Motion joints follow meta/dataset order; write APIs expect asset.joint_names order.
        missing = [n for n in self.motion.joint_names if n not in self.robot.joint_names]
        if missing:
            raise ValueError(
                f"Motion joints missing from robot.joint_names: {missing}"
            )
        self.motion_joint_ids = torch.tensor(
            [self.robot.joint_names.index(n) for n in self.motion.joint_names],
            device=self.device,
            dtype=torch.long,
        )
        
        self.future_offsets = torch.tensor(
            self.future_offsets_cfg, dtype=torch.long, device=self.device
        )
        self.time_step_offset = torch.zeros(
            self.num_envs,
            dtype=torch.long,
            device=self.device,
        )
        self.is_standing_env = torch.zeros(
            self.num_envs, 1, dtype=torch.bool, device=self.device
        )

        self.metrics["error_anchor_pos"] = torch.zeros(
            self.num_envs, device=self.device
        )
        self.metrics["error_anchor_rot"] = torch.zeros(
            self.num_envs, device=self.device
        )
        self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)

        self.clip_history = torch.zeros(self.motion.num_clips, 20,dtype=torch.bool,device=self.device)
        self.clip_num = torch.zeros(self.motion.num_clips,dtype=torch.long,device=self.device)

        self.marker = None
        self.goal_object_marker = None
        self.object_marker = None
        if self.env.sim.has_gui():
            self.marker = self.env.scene.create_frame_marker(
                "/Visuals/Command/target_pose",
                scale=(0.08, 0.08, 0.08),
            )
            self.goal_object_marker = self.env.scene.create_frame_marker(
                "/Visuals/Command/goal_object",
                scale=(0.1, 0.1, 0.1),
            )
            self.object_marker = self.env.scene.create_frame_marker(
                "/Visuals/Command/object",
                scale=(0.1, 0.1, 0.1),
            )

        self._valid_local_frames = self._build_valid_frame_cache()
        self._valid_clip_ids = torch.tensor(
            [clip_id for clip_id, frames in enumerate(self._valid_local_frames) if frames.numel()],
            dtype=torch.long,
            device=self.device,
        )#clip ids that have at least one valid goal frame
        if self.raw_sequence:
            # Same family split as the paired Teachers. No contact labels or goal
            # information enter trajectory sampling or the training horizon.
            from ..raw_tracking import training_ids
            self._valid_clip_ids = training_ids(self.motion, self.device)
        if self._valid_clip_ids.numel() == 0:
            raise RuntimeError("Motion dataset has no contact-labelled goal frames")
        self.clip_ids = self._valid_clip_ids[torch.randint(
            0,self._valid_clip_ids.numel(), (self.num_envs,), device=self.device
        )]
        self._goal_counts = torch.tensor([v.numel() for v in self._valid_local_frames], device=self.device)
        self._goal_table = torch.nn.utils.rnn.pad_sequence(self._valid_local_frames, batch_first=True)
        self.local_ids = torch.empty_like(self.clip_ids)
        self._sample_goal_frames()
        self._set_goal_target()

    def _build_valid_frame_cache(self) -> tuple[torch.Tensor, ...]:
        if self.raw_sequence:
            return tuple((n - 1).reshape(1).long() for n in self.motion.clip_lengths)
        valid_frames = []
        for clip_id in range(self.motion.num_clips):
            local_ids = torch.arange(self.motion.clip_lengths[clip_id], device=self.device)
            clip_ids = torch.full_like(local_ids, clip_id)
            frames = local_ids[is_valid_goal_frame(self.motion, clip_ids, local_ids)]
            valid_frames.append(frames)
        return tuple(valid_frames)

    def _sample_goal_frames(self, ids=slice(None)):
        clips = self.clip_ids[ids]
        slot = (torch.rand(clips.shape, device=self.device) * self._goal_counts[clips]).long()
        self.local_ids[ids] = self._goal_table[clips, slot]

    def get_state(self) -> dict[str, torch.Tensor]:
        return {
            "clip_ids": self.clip_ids,
            "time_step_offset": self.time_step_offset,
            "step_count": self.env.episode_length_buf,
        }

    # -- future time steps
    @property
    def _future_ts(self) -> torch.Tensor:
        """(num_envs, num_offsets) clamped future time step indices."""
        future = self.time_steps.unsqueeze(1) + self.future_offsets.unsqueeze(0)
        clip_lengths = self.motion.clip_lengths[self.clip_ids].unsqueeze(1)
        return future.clamp(max=clip_lengths - 1)

    @property
    def time_steps(self) -> torch.Tensor:
        clip_lengths = self.motion.clip_lengths[self.clip_ids]
        return (
            self.env.episode_length_buf.squeeze(-1) - self.time_step_offset
        ).clamp(min=torch.zeros_like(clip_lengths), max=clip_lengths - 1)
    
    @property
    def _frame_idx(self) -> torch.Tensor:
        return self.motion.frame_indices(self.clip_ids, self.time_steps)
    
    @property
    def _future_frame_idx(self) -> torch.Tensor:
        clip_starts = self.motion.clip_starts[self.clip_ids].unsqueeze(1)
        return clip_starts + self._future_ts

    # -- motion data properties
    @property
    def ref_contact_label(self) -> torch.Tensor:
        return self.motion.contact_label[self._frame_idx]

    @property
    def future_contact_label(self) -> torch.Tensor:
        return self.motion.contact_label[self._future_frame_idx]

    @property
    def joint_pos(self) -> torch.Tensor:
        return self.motion.joint_pos[self._frame_idx]

    @property
    def future_joint_pos(self) -> torch.Tensor:
        """Future reference joint positions. (num_envs, num_offsets * num_joints)"""
        return self.motion.joint_pos[self._future_frame_idx]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.motion.joint_vel[self._frame_idx]

    @property
    def future_joint_vel(self) -> torch.Tensor:
        """Future reference joint velocities. (num_envs, num_offsets * num_joints)"""
        return self.motion.joint_vel[self._future_frame_idx]

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return (
            self.motion._body_pos_w[self._frame_idx, self.motion_anchor_index]
            + self.env.episode_origin
        )

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.motion._body_quat_w[self._frame_idx, self.motion_anchor_index]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self.motion._body_lin_vel_w[self._frame_idx, self.motion_anchor_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self.motion._body_ang_vel_w[self._frame_idx, self.motion_anchor_index]

    # -- future anchor/body (num_envs, num_offsets, ...)
    @property
    def future_anchor_pos_w(self) -> torch.Tensor:
        return self.motion._body_pos_w[
            self._future_frame_idx, self.motion_anchor_index
        ] + self.env.episode_origin.unsqueeze(1)

    @property
    def future_anchor_quat_w(self) -> torch.Tensor:
        return self.motion._body_quat_w[self._future_frame_idx, self.motion_anchor_index]

    @property
    def future_body_pos_w(self) -> torch.Tensor:
        return (
            self.motion._body_pos_w[self._future_frame_idx]
            + self.env.episode_origin[:, None, None, :]
        )

    @property
    def future_body_quat_w(self) -> torch.Tensor:
        return self.motion._body_quat_w[self._future_frame_idx]

    @property
    def ref_obj_pos_w(self) -> torch.Tensor:
        return self.motion.object_pos_w[self._frame_idx] + self.env.episode_origin

    @property
    def ref_obj_quat_w(self) -> torch.Tensor:
        return self.motion.object_quat_w[self._frame_idx]

    @property
    def ref_obj_lin_vel_w(self) -> torch.Tensor:
        return self.motion.object_lin_vel_w[self._frame_idx]

    @property
    def ref_obj_ang_vel_w(self) -> torch.Tensor:
        return self.motion.object_ang_vel_w[self._frame_idx]

    @property
    def future_obj_pos_w(self) -> torch.Tensor:
        return self.motion.object_pos_w[
            self._future_frame_idx
        ] + self.env.episode_origin.unsqueeze(1)

    @property
    def future_obj_quat_w(self) -> torch.Tensor:
        return self.motion.object_quat_w[self._future_frame_idx]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return (
            self.motion._body_pos_w[self._frame_idx]
            + self.env.episode_origin[:, None, :]
        )

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self.motion._body_quat_w[self._frame_idx]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self.motion._body_lin_vel_w[self._frame_idx]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self.motion._body_ang_vel_w[self._frame_idx]

    # -- robot data properties
    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.robot.data.joint_pos

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self.robot.data.joint_vel

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[:, :]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w[:, :]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_lin_vel_w[:, :]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_ang_vel_w[:, :]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[:, self.robot_anchor_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w[:, self.robot_anchor_index]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_lin_vel_w[:, self.robot_anchor_index]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_ang_vel_w[:, self.robot_anchor_index]

    @property
    def obj_pos_w(self) -> torch.Tensor:
        return self.object.data.root_link_pos_w

    @property
    def obj_quat_w(self) -> torch.Tensor:
        return self.object.data.root_link_quat_w

    @property
    def obj_lin_vel_w(self) -> torch.Tensor:
        return self.object.data.root_link_lin_vel_w

    @property
    def obj_ang_vel_w(self) -> torch.Tensor:
        return self.object.data.root_link_ang_vel_w
    
    def symmetry_transform(self) -> SymmetryTransform:
        # Identity: safe default (no LR joint mapping assumptions).
        dim = self.command.shape[-1]
        return SymmetryTransform(torch.arange(dim), torch.ones(dim))

    def _motion_start_state(
        self, env_ids: torch.Tensor, clip_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        frame_idx = self.motion.frame_indices(
            clip_ids, -self.time_step_offset[env_ids]
        )
        anchor_pos = (
            self.motion._body_pos_w[frame_idx, self.motion_anchor_index]
            + self.env.episode_origin[env_ids]
        )
        anchor_quat = self.motion._body_quat_w[frame_idx, self.motion_anchor_index]
        joint_pos = self.motion.joint_pos[frame_idx]
        joint_vel = self.motion.joint_vel[frame_idx]
        obj_pos = self.motion.object_pos_w[frame_idx] + self.env.episode_origin[env_ids]
        obj_quat = self.motion.object_quat_w[frame_idx]
        obj_lin_vel = self.motion.object_lin_vel_w[frame_idx]
        obj_ang_vel = self.motion.object_ang_vel_w[frame_idx]
        return (
            anchor_pos,
            anchor_quat,
            joint_pos,
            joint_vel,
            obj_pos,
            obj_quat,
            obj_lin_vel,
            obj_ang_vel,
        )

    def _resample_command(self, env_ids: torch.Tensor):

        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        n = env_ids.numel()

        self.clip_ids[env_ids] = self._valid_clip_ids[torch.randint(
            0,self._valid_clip_ids.numel(), (env_ids.numel(),), device=self.device
        )]
        self.time_step_offset[env_ids] = 0

        request = getattr(self, "hand_request", None)
        if request is not None and request.paired:
            self.clip_ids[env_ids] = request.pool_host[env_ids] if hasattr(request, "pool_host") else env_ids // 3
            self.local_ids[env_ids] = request.eval_goal[self.clip_ids[env_ids]]
        else:
            self._sample_goal_frames(env_ids)
        transport=getattr(request,"transport",False) and not request.paired
        if transport:
            from ..program import sample
            u=sample(request,self,env_ids)
        self._set_goal_target(env_ids)
        if transport and not request.effects_curriculum:
            # Bounded, initially small perturbations preserve the support surface.
            perturb=(torch.rand(n,2,device=self.device)*2-1)*(.12*u)
            self.goal_target.object_pos_w[env_ids,:2]+=perturb

        horizon = torch.ceil((self.local_ids[env_ids] + 1).float() * self.horizon_multiplier).long()
        from ..restarts import rsi_start
        restart = rsi_start(self, request, env_ids)
        if restart is not None:
            self.time_step_offset[env_ids] = -restart
            horizon = (horizon - restart).clamp_min(1)
        if transport:
            horizon=torch.full_like(horizon,430)
        if hasattr(request, "pool_host") and not request.tracking_only:
            horizon = torch.full_like(horizon,430) if hasattr(request,"clock") else horizon + 50
        if self.reference_reset:
            # Reset is state 0, not a transition. Reward 1 reads frame 1.
            # All lanes terminate at the requested frame, without 50/430-step padding.
            horizon=(self.local_ids[env_ids]+self.time_step_offset[env_ids]).clamp_min(1)
        self.env.max_episode_length[env_ids] = horizon.unsqueeze(-1)

        (
            anchor_pos,
            anchor_quat,
            joint_pos,
            joint_vel,
            obj_pos,
            obj_quat,
            obj_lin_vel,
            obj_ang_vel,
        ) = self._motion_start_state(env_ids, self.clip_ids[env_ids])

        if (getattr(request,"variant","").startswith(("E2","E4","smokeBody"))
                and not request.paired):
            # Reject near-body initializations using a conservative expanded table box.
            from ..fidelity import progress
            from active_adaptation.utils.math import quat_rotate_inverse
            u=min(1.,max(0.,(progress(request)-.25)/.5))
            rand=torch.rand(n,5,device=self.device)*2-1
            candidate=obj_pos.clone()
            candidate[:,:2]+=rand[:,:2]*(.03+.09*u)
            angle=rand[:,2]*(5+15*u)*torch.pi/360
            zeros=torch.zeros_like(angle)
            rot=quat_mul(torch.stack((angle.cos(),zeros,zeros,angle.sin()),1),obj_quat)
            first=self.motion.frame_indices(self.clip_ids[env_ids],torch.zeros_like(self.clip_ids[env_ids]))
            pts=self.motion._body_pos_w[first]+self.env.episode_origin[env_ids,None]
            local=quat_rotate_inverse(rot[:,None].expand(-1,pts.shape[1],-1),pts-candidate[:,None])
            clear=((local[:,:,:2].abs()>.27).any(2)|(local[:,:,2]>.12)).all(1)
            use=clear & (rand[:,3]<0)
            obj_pos=torch.where(use[:,None],candidate,obj_pos)
            obj_quat=torch.where(use[:,None],rot,obj_quat)
            self.goal_target.object_initial_pos_w[env_ids]=obj_pos
            self.goal_target.object_initial_quat_w[env_ids]=obj_quat
            self.goal_target.object_pos_w[env_ids,:2]+=rand[:,[3,4]]*.05*u

        root_lin_vel = torch.zeros(n, 3, device=self.device)
        root_ang_vel = torch.zeros(n, 3, device=self.device)

        if self.reference_reset:
            f0=self.motion.frame_indices(self.clip_ids[env_ids], -self.time_step_offset[env_ids])
            root_lin_vel=self.motion._body_lin_vel_w[f0,self.motion_anchor_index]
            root_ang_vel=self.motion._body_ang_vel_w[f0,self.motion_anchor_index]
        if restart is not None:
            frame = self.motion.frame_indices(self.clip_ids[env_ids], restart)
            initialized = (restart>0)[:,None]
            root_lin_vel = torch.where(initialized,self.motion._body_lin_vel_w[frame,self.motion_anchor_index],root_lin_vel)
            root_ang_vel = torch.where(initialized,self.motion._body_ang_vel_w[frame,self.motion_anchor_index],root_ang_vel)
            self.goal_target.object_initial_pos_w[env_ids] = obj_pos
            self.goal_target.object_initial_quat_w[env_ids] = obj_quat
        if transport and request.effects_curriculum:
            from ..transport import targets
            obj_pos, obj_quat = targets(request, self, env_ids, anchor_pos, obj_pos, obj_quat, u)
        if hasattr(request, "external"):
            # External reset and goal. No kinematic state or target from the metadata slot survives.
            state = request.external
            origin = self.env.episode_origin[env_ids]
            anchor_pos = state["root_pos_w"][env_ids]+origin
            anchor_quat = state["root_quat_w"][env_ids]
            joint_pos, joint_vel = state["joint_pos"][env_ids], state["joint_vel"][env_ids]
            root_lin_vel = state["root_lin_vel_w"][env_ids]
            root_ang_vel = state["root_ang_vel_w"][env_ids]
            obj_pos = state["object_pos_w"][env_ids]+origin
            obj_quat = state["object_quat_w"][env_ids]
            obj_lin_vel = state["object_lin_vel_w"][env_ids]
            obj_ang_vel = state["object_ang_vel_w"][env_ids]
            target = self.goal_target
            target.object_initial_pos_w[env_ids] = obj_pos
            target.object_initial_quat_w[env_ids] = obj_quat
            target.object_pos_w[env_ids] = state["goal"][env_ids]+origin
            target.object_quat_w[env_ids] = state["quat"][env_ids]
            target.root_pos_w[env_ids] = anchor_pos
            target.root_quat_w[env_ids] = anchor_quat
            target.contact[env_ids] = 0

        # Isaac's generic writer expects COM velocity. Reference and
        # robot_anchor_lin_vel_w both describe the pelvis link origin.
        write_root = (self.robot.write_root_link_state_to_sim
                      if self.reference_reset and self.env.backend == "isaac"
                      else self.robot.write_root_state_to_sim)
        write_root(
            torch.cat([anchor_pos, anchor_quat, root_lin_vel, root_ang_vel], dim=-1),
            env_ids=env_ids,
        )
        self.robot.write_joint_state_to_sim(
            joint_pos,
            joint_vel,
            joint_ids=self.motion_joint_ids,
            env_ids=env_ids,
        )

        if self.object is not None:
            obj_state = torch.cat(
                [obj_pos, obj_quat, obj_lin_vel, obj_ang_vel], dim=-1
            )
            self.object.write_root_state_to_sim(obj_state, env_ids=env_ids)
    
    def _update_clip_statistics(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return

        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        success = self.env.stats["success"][env_ids].reshape(-1).bool()
        # Stable per-clip ranks preserve circular history even for simultaneous resets.
        clips, order = self.clip_ids[env_ids].sort(stable=True)
        counts = torch.zeros_like(self.clip_num).scatter_add_(0, clips, torch.ones_like(clips))
        offsets = counts.cumsum(0) - counts
        rank = torch.arange(clips.numel(), device=self.device) - offsets[clips]
        width = self.clip_history.shape[1]
        keep = rank >= counts[clips] - width
        slot = (self.clip_num[clips] + rank) % width
        self.clip_history[clips[keep], slot[keep]] = success[order[keep]]
        self.clip_num.add_(counts)

    def print_clip_success_rates(self) -> None:
        valid_count = self.clip_num.clamp(max=self.clip_history.shape[1]).clamp(min=1)
        success_rate = self.clip_history.float().sum(dim=1) / valid_count
        print(success_rate.detach().cpu())
        

    @override
    def reset(self, env_ids: torch.Tensor, tensordict: TensorDictBase):
        self._resample_command(env_ids)
        self._update_metrics()

    @override
    def sync_state(self) -> None:
        self._update_metrics()
        self.body_pos_diff = (
            self.body_pos_w[:, self.motion_body_indices]
            - self.robot_body_pos_w[:, self.body_indices]
        )

    def _set_goal_target(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        else:
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        # target = extract_goal_target(
        #     self.motion,
        #     self.clip_ids[env_ids],
        #     self.env.episode_origin[env_ids],
        #     self.motion_anchor_index,
        # )
        target = extract_goal_from_motion_frame(
            self.motion,
            self.clip_ids[env_ids],
            self.local_ids[env_ids],
            self.env.episode_origin[env_ids],
            self.motion_anchor_index,
        )
        if self.goal_target is None:
            self.goal_target = GoalTarget(
                object_pos_w=torch.empty(self.num_envs, 3, device=self.device),
                object_quat_w=torch.empty(self.num_envs, 4, device=self.device),
                root_pos_w=torch.empty(self.num_envs, 3, device=self.device),
                root_quat_w=torch.empty(self.num_envs, 4, device=self.device),
                object_initial_pos_w=torch.empty(self.num_envs, 3, device=self.device),
                object_initial_quat_w=torch.empty(self.num_envs, 4, device=self.device),
                contact=torch.empty(self.num_envs, target.contact.shape[-1], device=self.device),
            )
        for name in (
            "object_pos_w",
            "object_quat_w",
            "root_pos_w",
            "root_quat_w",
            "object_initial_pos_w",
            "object_initial_quat_w",
            "contact",
        ):
            getattr(self.goal_target, name)[env_ids] = getattr(target, name)
    
    @override
    def update(self) -> None:
        done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        for key in self.env.termination_funcs.keys():
            term = self.env.stats["termination", key].reshape(self.num_envs).bool()
            done |= term

        env_ids = done.nonzero().squeeze(-1)
        if len(env_ids) == 0:
            return
        if hasattr(self,"hand_request"):
            self.hand_request.finish(env_ids)
        self._update_clip_statistics(env_ids)

    def _update_metrics(self) -> None:
        self.metrics["error_anchor_pos"] = torch.norm(
            self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1
        )
        self.metrics["error_anchor_rot"] = _quat_error_magnitude(
            self.anchor_quat_w, self.robot_anchor_quat_w
        )
        self.metrics["error_body_pos"] = torch.norm(
            self.body_pos_w[:, self.motion_body_indices]
            - self.robot_body_pos_w[:, self.body_indices],
            dim=-1,
        ).mean(dim=-1)
        self.metrics["error_body_rot"] = _quat_error_magnitude(
            self.body_quat_w[:, self.motion_body_indices],
            self.robot_body_quat_w[:, self.body_indices],
        ).mean(dim=-1)
        self.metrics["error_joint_pos"] = torch.norm(
            self.joint_pos - self.robot_joint_pos[:, self.motion_joint_ids], dim=-1
        )
        self.metrics["error_joint_vel"] = torch.norm(
            self.joint_vel - self.robot_joint_vel[:, self.motion_joint_ids], dim=-1
        )

    @override
    def debug_draw(self) -> None:
        ref_body_pos = self.body_pos_w[:, self.motion_body_indices]
        ref_body_quat = self.body_quat_w[:, self.motion_body_indices]
        sim_body_pos = self.robot_body_pos_w[:, self.body_indices]
        if self.marker is not None:
            self.marker.visualize(
                translations=ref_body_pos.reshape(-1, 3),
                orientations=ref_body_quat.reshape(-1, 4),
            )
        if self.goal_object_marker is not None:
            target = self.goal_target
            if target is not None:
                self.goal_object_marker.visualize(
                    translations=target.object_pos_w,
                    orientations=target.object_quat_w,
                )
        if self.object_marker is not None:
            self.object_marker.visualize(
                translations=self.obj_pos_w,
                orientations=self.obj_quat_w,
            )
        self.env.scene.draw_vector(
            sim_body_pos.reshape(-1, 3),
            self.body_pos_diff.reshape(-1, 3),
            color=(1.0, 0.0, 0.0, 1.0),
        )
