from __future__ import annotations

import torch
from .hand_request import freedom
from tensordict import TensorDictBase
from typing import TYPE_CHECKING
from typing_extensions import override

from active_adaptation.envs.mdp.rewards.base import RewardV2
from active_adaptation.envs.utils import find_bodies, find_joints, find_sensor_bodies
from active_adaptation.utils.math import (
    axis_angle_from_quat,
    quat_conjugate,
    quat_mul,
    quat_rotate,
    quat_rotate_inverse,
)
from hoi1.smp import (
    FEATURE_PROFILES,
    MotionFeatureBuffer,
    load_prior,
)
from hoi1.commands.data import _resolve_motion_path

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.sensors import ContactSensor
    from hoi1.commands import HoiCommands


def _quat_error_magnitude(q_des: torch.Tensor, q_act: torch.Tensor) -> torch.Tensor:
    q_rel = quat_mul(q_des, quat_conjugate(q_act))
    return axis_angle_from_quat(q_rel).norm(dim=-1)


class smp_guidance_reward(RewardV2):
    """Frozen G1 score-matching prior reward, evaluated on a rolling motion window.

    The checkpoint profile defines its joint layout. ``joint_ids`` is resolved
    by name once, so the interleaved G1 HOI simulation layout and hand joints
    cannot silently corrupt the prior input.
    """

    def __init__(
        self,
        weight: float,
        checkpoint_path: str,
        fixed_timesteps: tuple[int, ...] = (8, 15, 22),
        ws: float = 4.0,
        normalize: bool = True,
        feature_profile: str = "lower_body",
        track_var: bool = False,
    ):
        super().__init__(weight, track_var=track_var)
        self.checkpoint_path = _resolve_motion_path(checkpoint_path)
        self.fixed_timesteps = tuple(fixed_timesteps)
        self.ws = float(ws)
        self.normalize = bool(normalize)
        if feature_profile not in FEATURE_PROFILES:
            raise ValueError(f"Unknown SMP feature_profile {feature_profile!r}")
        self.feature_profile = feature_profile

    @override
    def _initialize(self, env):
        super()._initialize(env)
        self.robot = self.env.scene.entities["robot"]
        joint_names, ee_body_names = FEATURE_PROFILES[self.feature_profile]
        try:
            self.joint_ids = [self.robot.joint_names.index(name) for name in
            joint_names]
        except ValueError as exc:
            missing = [name for name in joint_names if name not in
            self.robot.joint_names]
            raise ValueError(f"SMP joints missing from robot: {missing}")
        self.joint_ids = torch.tensor(self.joint_ids, dtype=torch.long, device=self.device)
        
        self.pelvis_ids, _ = find_bodies(self.robot, "pelvis")
        self.pelvis_id = int(self.pelvis_ids[0])
        
        try:
            self.ee_ids = [self.robot.body_names.index(name) for name in
            ee_body_names]
        except ValueError as exc:
            missing = [name for name in ee_body_names if name not in
            self.robot.body_names]
            raise ValueError(f"SMP end-effector bodies missing from robot:{missing}")
        self.ee_ids = torch.tensor(self.ee_ids, dtype=torch.long, device=self.device)
        
        self.model, self.scheduler, self.q_low, self.q_high, window_size, checkpoint_profile = load_prior(self.checkpoint_path, self.device)
        if checkpoint_profile != self.feature_profile:
            raise ValueError(
                f"Configured SMP profile {self.feature_profile!r} does not match "
                f"checkpoint profile {checkpoint_profile!r}"
            )
        for timestep in self.fixed_timesteps:
            if not 0 <= timestep < self.scheduler.num_timesteps:
                raise ValueError(f"fixed_timestep {timestep} is outside the checkpoint schedule")
        self.buffer = MotionFeatureBuffer(
            self.num_envs, window_size, self.device, self.feature_profile
        )
        self.err_mean = torch.ones(self.scheduler.num_timesteps, device=self.device)
        self.err_count = torch.zeros(self.scheduler.num_timesteps, device=self.device, dtype=torch.long)

    def _frame(self):
        pelvis = self.pelvis_id
        return (
            self.robot.data.body_link_pos_w[:, pelvis],
            self.robot.data.body_link_quat_w[:, pelvis],
            self.robot.data.body_lin_vel_w[:, pelvis],
            self.robot.data.body_ang_vel_w[:, pelvis],
            self.robot.data.body_link_pos_w[:, self.ee_ids],
            self.robot.data.joint_pos[:, self.joint_ids],
        )

    @override
    def reset(self, env_ids, tensordict):
        del tensordict
        self.buffer.reset(env_ids, tuple(value[env_ids] for value in self._frame()))

    @override
    def _compute(self) -> torch.Tensor:
        self.buffer.update(self._frame())
        x0 = 2.0 * (self.buffer.features() - self.q_low) / (self.q_high - self.q_low + 1e-8) - 1.0
        err = torch.zeros(self.num_envs, device=self.device)
        with torch.no_grad():
            for timestep in self.fixed_timesteps:
                t = torch.full((self.num_envs,), timestep, dtype=torch.long, device=self.device)
                noise = torch.randn_like(x0)
                mse = (self.model(self.scheduler.add_noise(x0, noise, t), t) - noise).square().mean(dim=(-1, -2))
                if self.normalize:
                    count = int(self.err_count[timestep])
                    batch_mean = mse.mean()
                    self.err_mean[timestep] = batch_mean if count == 0 else (self.err_mean[timestep] * count + batch_mean * self.num_envs) / (count + self.num_envs)
                    self.err_count[timestep] += self.num_envs
                    mse = mse / self.err_mean[timestep].clamp_min(1e-4)
                err += mse
        return torch.exp(-self.ws * err.div(len(self.fixed_timesteps))).unsqueeze(-1)


class motion_anchor_position_error_exp(RewardV2["HoiCommands"]):
    def __init__(self, weight: float, std: float, track_var: bool = False):
        super().__init__(weight, track_var=track_var)
        self.std = std

    @override
    def _compute(self) -> torch.Tensor:
        diff = self.command_manager.anchor_pos_w - self.command_manager.robot_anchor_pos_w
        error = diff.square().sum(dim=-1, keepdim=True)
        return (1.-0.6*freedom(self.command_manager))*torch.exp(-error / (self.std**2))


class motion_anchor_orientation_error_exp(RewardV2["HoiCommands"]):
    def __init__(self, weight: float, std: float, track_var: bool = False):
        super().__init__(weight, track_var=track_var)
        self.std = std
    
    @override
    def _initialize(self, env):
        super()._initialize(env)
        self.compute_error = torch.compile(_quat_error_magnitude)

    @override
    def _compute(self) -> torch.Tensor:
        theta = self.compute_error(
            self.command_manager.anchor_quat_w,
            self.command_manager.robot_anchor_quat_w,
        )
        error = theta.square().reshape(self.num_envs, 1)
        return (1.-0.35*freedom(self.command_manager))*torch.exp(-error / (self.std**2))


class motion_body_position_error_exp(RewardV2["HoiCommands"]):
    def __init__(self, weight: float, std: float, body_names: list[str], xy_only: bool = False, track_var: bool = False):
        super().__init__(weight, track_var=track_var)
        self.std = float(std)
        self.body_names = body_names
        self.xy_only = xy_only
    
    @override
    def _initialize(self, env):
        super()._initialize(env)
        self.release = 1.0 if any("elbow" in name or "wrist" in name for name in self.body_names) else 0.35
        self.body_indices, self.body_names = self.command_manager.robot.find_bodies(self.body_names, preserve_order=True)
        self.body_indices = torch.tensor(self.body_indices, device=self.device)
        self.motion_body_indices = [self.command_manager.motion_body_names.index(name) for name in self.body_names]
        self.motion_body_indices = torch.tensor(self.motion_body_indices, device=self.device)
        self.ndims = 2 if self.xy_only else 3

    @override
    def _compute(self) -> torch.Tensor:
        diff = (
            self.command_manager.body_pos_w[:, self.motion_body_indices, :self.ndims]
            - self.command_manager.robot_body_pos_w[:, self.body_indices, :self.ndims]
        )
        error = diff.square().sum(dim=-1)  # (N, B)
        return (1.-self.release*freedom(self.command_manager))*torch.exp(-error / (self.std**2)).mean(dim=-1, keepdim=True)


class motion_body_orientation_error_exp(RewardV2["HoiCommands"]):

    def __init__(self, weight: float, std: float, body_names: list[str], track_var: bool = False):
        super().__init__(weight, track_var=track_var)
        self.std = float(std)
        self.body_names = body_names
    
    @override
    def _initialize(self, env):
        super()._initialize(env)
        self.release = 1.0 if any("elbow" in name or "wrist" in name for name in self.body_names) else 0.35
        self.body_indices, self.body_names = self.command_manager.robot.find_bodies(self.body_names, preserve_order=True)
        self.body_indices = torch.tensor(self.body_indices, device=self.device)
        self.motion_body_indices = [self.command_manager.motion_body_names.index(name) for name in self.body_names]
        self.motion_body_indices = torch.tensor(self.motion_body_indices, device=self.device)
        self.compute_error = torch.compile(_quat_error_magnitude)

    @override
    def _compute(self) -> torch.Tensor:
        error = (
            self.compute_error(
                self.command_manager.body_quat_w[:, self.motion_body_indices],
                self.command_manager.robot_body_quat_w[:, self.body_indices],
            )
            ** 2
        )
        return (1.-self.release*freedom(self.command_manager))*torch.exp(-error / (self.std**2)).mean(dim=-1, keepdim=True)


class motion_body_linear_velocity_error_exp(RewardV2["HoiCommands"]):
    def __init__(self, weight: float, std: float, track_var: bool = False):
        super().__init__(weight, track_var=track_var)
        self.std = float(std)

    @override
    def _compute(self) -> torch.Tensor:
        mbi = self.command_manager.motion_body_indices
        bi = self.command_manager.body_indices
        diff = self.command_manager.body_lin_vel_w[:, mbi] - self.command_manager.robot_body_lin_vel_w[:, bi]
        error = diff.square().sum(dim=-1)  # (N, B)
        mean_error = error.mean(dim=-1, keepdim=True)
        return torch.exp(-mean_error / (self.std**2))


class motion_body_angular_velocity_error_exp(RewardV2["HoiCommands"]):
    def __init__(self, weight: float, std: float, track_var: bool = False):
        super().__init__(weight, track_var=track_var)
        self.std = float(std)

    @override
    def _compute(self) -> torch.Tensor:
        mbi = self.command_manager.motion_body_indices
        bi = self.command_manager.body_indices
        diff = self.command_manager.body_ang_vel_w[:, mbi] - self.command_manager.robot_body_ang_vel_w[:, bi]
        error = diff.square().sum(dim=-1)  # (N, B)
        mean_error = error.mean(dim=-1, keepdim=True)
        return torch.exp(-mean_error / (self.std**2))

class object_position_error_exp(RewardV2["HoiCommands"]):
    def __init__(self, weight: float, std: float, track_var: bool = False):
        super().__init__(weight, track_var=track_var)
        self.std = float(std)

    @override
    def _compute(self) -> torch.Tensor:
        error = (
            self.command_manager.ref_obj_pos_w - self.command_manager.obj_pos_w
        ).square().sum(dim=-1, keepdim=True)
        req = getattr(self.command_manager, "hand_request", None)
        gate = 1.0 - freedom(self.command_manager) if getattr(req, "program", False) else 1.0
        return gate * torch.exp(-error / (self.std**2))


class goal_object_position_error_exp(object_position_error_exp):
    @override
    def _compute(self) -> torch.Tensor:
        target = self.command_manager.goal_target
        error = (target.object_pos_w - self.command_manager.obj_pos_w).square().sum(dim=-1, keepdim=True)
        return torch.exp(-error / (self.std**2))


class goal_object_progress(RewardV2["HoiCommands"]):
    """Reward one-step progress toward the fixed final object goal."""

    def __init__(
        self,
        weight: float,
        position_scale: float = 1.0,
        orientation_scale: float = 0.5,
        clip: float = 0.05,
        track_var: bool = False,
    ):
        super().__init__(weight, track_var=track_var)
        if position_scale <= 0.0:
            raise ValueError("position_scale must be positive")
        if orientation_scale <= 0.0:
            raise ValueError("orientation_scale must be positive")
        if clip <= 0.0:
            raise ValueError("clip must be positive")
        self.position_scale = float(position_scale)
        self.orientation_scale = float(orientation_scale)
        self.clip = float(clip)

    @override
    def _initialize(self, env):
        super()._initialize(env)
        self.previous_potential = torch.zeros(
            self.num_envs, 1, dtype=torch.float32, device=self.device
        )

    def _potential(self) -> torch.Tensor:
        cmd = self.command_manager
        target = cmd.goal_target
        position_error = (
            target.object_pos_w - cmd.obj_pos_w
        ).norm(dim=-1, keepdim=True)
        orientation_error = _quat_error_magnitude(
            target.object_quat_w, cmd.obj_quat_w
        ).reshape(self.num_envs, 1)
        return (
            position_error / self.position_scale
            + orientation_error / self.orientation_scale
        )

    @override
    def reset(self, env_ids: torch.Tensor, tensordict: TensorDictBase) -> None:
        del tensordict
        self.previous_potential[env_ids] = self._potential()[env_ids]

    @override
    def _compute(self) -> torch.Tensor:
        potential = self._potential()
        progress = self.previous_potential - potential
        self.previous_potential.copy_(potential)
        return progress.clamp(min=-self.clip, max=self.clip)


class goal_success_bonus(RewardV2["HoiCommands"]):
    """One-step bonus when the fixed final object goal is reached."""

    def __init__(
        self,
        weight: float,
        object_pos_threshold: float,
        object_ori_threshold: float,
        track_var: bool = False,
        contact_fraction: float = 0.,
    ):
        super().__init__(weight, track_var=track_var)
        if not 0 <= contact_fraction <= 1:
            raise ValueError("contact_fraction must be in [0,1]")
        self.contact_fraction = contact_fraction
        self.object_pos_threshold = float(object_pos_threshold)
        self.object_ori_threshold = float(object_ori_threshold)

    @override
    def _compute(self) -> torch.Tensor:
        cmd = self.command_manager
        target = cmd.goal_target
        position_error = (
            target.object_pos_w - cmd.obj_pos_w
        ).norm(dim=-1, keepdim=True)
        orientation_error = _quat_error_magnitude(
            target.object_quat_w, cmd.obj_quat_w
        ).reshape(self.num_envs, 1)
        success = (
            (position_error <= self.object_pos_threshold)
            & (orientation_error <= self.object_ori_threshold)
        )
        bonus = success.float()
        if self.contact_fraction:
            hand = cmd.hand_request
            qualified = (hand.strict & ~hand.violated)[:,None] if getattr(hand,"rich",False) else hand.hit[:, :1]
            bonus *= (1. - self.contact_fraction) + self.contact_fraction * qualified.float()
        return bonus


class object_orientation_error_exp(RewardV2["HoiCommands"]):
    def __init__(self, weight: float, std: float, track_var: bool = False):
        super().__init__(weight, track_var=track_var)
        self.std = float(std)
    
    @override
    def _initialize(self, env):
        super()._initialize(env)
        self.compute_error = torch.compile(_quat_error_magnitude)

    @override
    def _compute(self) -> torch.Tensor:
        error = self.compute_error(
            self.command_manager.ref_obj_quat_w,
            self.command_manager.obj_quat_w,
        ).square().reshape(self.num_envs, 1)
        req = getattr(self.command_manager, "hand_request", None)
        gate = 1.0 - freedom(self.command_manager) if getattr(req, "program", False) else 1.0
        return gate * torch.exp(-error / (self.std**2))


class goal_object_orientation_error_exp(object_orientation_error_exp):
    @override
    def _compute(self) -> torch.Tensor:
        target = self.command_manager.goal_target
        error = self.compute_error(target.object_quat_w, self.command_manager.obj_quat_w).square().reshape(self.num_envs, 1)
        return torch.exp(-error / (self.std**2))


class goal_root_position_error_exp(RewardV2["HoiCommands"]):
    def __init__(self, weight: float, std: float, track_var: bool = False):
        super().__init__(weight, track_var=track_var)
        self.std = float(std)

    @override
    def _compute(self) -> torch.Tensor:
        target = self.command_manager.goal_target
        error = (target.root_pos_w - self.command_manager.robot_anchor_pos_w).square().sum(dim=-1, keepdim=True)
        return torch.exp(-error / (self.std**2))


class goal_root_orientation_error_exp(RewardV2["HoiCommands"]):
    def __init__(self, weight: float, std: float, track_var: bool = False):
        super().__init__(weight, track_var=track_var)
        self.std = float(std)

    @override
    def _initialize(self, env):
        super()._initialize(env)
        self.compute_error = torch.compile(_quat_error_magnitude)

    @override
    def _compute(self) -> torch.Tensor:
        target = self.command_manager.goal_target
        error = self.compute_error(target.root_quat_w, self.command_manager.robot_anchor_quat_w).square().reshape(self.num_envs, 1)
        return torch.exp(-error / (self.std**2))


class object_linear_velocity_error_exp(RewardV2["HoiCommands"]):
    def __init__(self, weight: float, std: float, track_var: bool = False):
        super().__init__(weight, track_var=track_var)
        self.std = float(std)

    @override
    def _compute(self) -> torch.Tensor:
        error = (
            self.command_manager.ref_obj_lin_vel_w - self.command_manager.obj_lin_vel_w
        ).square().sum(dim=-1, keepdim=True)
        return torch.exp(-error / (self.std**2))


class object_angular_velocity_error_exp(RewardV2["HoiCommands"]):
    def __init__(self, weight: float, std: float, track_var: bool = False):
        super().__init__(weight, track_var=track_var)
        self.std = float(std)

    @override
    def _compute(self) -> torch.Tensor:
        error = (
            self.command_manager.ref_obj_ang_vel_w - self.command_manager.obj_ang_vel_w
        ).square().sum(dim=-1, keepdim=True)
        return torch.exp(-error / (self.std**2))


class motion_hand_obj_relative_pos_error_exp(RewardV2["HoiCommands"]):
    def __init__(
        self,
        weight: float,
        hand_body_names: list[str],
        std: float,
        track_var: bool = False,
    ):
        super().__init__(weight, track_var=track_var)
        self.std = float(std)
        self.hand_body_names = hand_body_names

    @override
    def _initialize(self, env):
        super()._initialize(env)
        self.body_indices, self.body_names = self.command_manager.robot.find_bodies(
            self.hand_body_names,
        )
        self.body_indices = torch.tensor(self.body_indices, device=self.device)
        self.motion_hand_indices = [self.command_manager.motion_body_names.index(name) for name in self.body_names]
        self.motion_hand_indices = torch.tensor(self.motion_hand_indices, device=self.device)
        
        if self.env.backend in ("isaac", "mjlab"):
            scene = self.env.scene
            self.marker = scene.create_sphere_marker(
                "/Visuals/Command/ref_hand_pos",
                (1.0, 0.0, 0.0),
                radius=0.02,
            )

    @override
    def _compute(self) -> torch.Tensor:
        cmd = self.command_manager
        n_hands = len(self.body_indices)

        ref_diff_w = cmd.body_pos_w[:, self.motion_hand_indices] - cmd.ref_obj_pos_w[:, None, :]
        ref_pos_obj = quat_rotate_inverse(
            cmd.ref_obj_quat_w[:, None, :].expand(-1, n_hands, -1),
            ref_diff_w,
        )

        sim_diff_w = cmd.robot_body_pos_w[:, self.body_indices] - cmd.obj_pos_w[:, None, :]
        sim_pos_obj = quat_rotate_inverse(
            cmd.obj_quat_w[:, None, :].expand(-1, n_hands, -1),
            sim_diff_w,
        )

        error = (ref_pos_obj - sim_pos_obj).square().sum(dim=-1).mean(dim=-1, keepdim=True)
        return (1.-1.0*freedom(self.command_manager))*torch.exp(-error / (self.std**2))
    
    @override
    def debug_draw(self):
        if self.env.backend in ("isaac", "mjlab"):
            self.marker.visualize(self.command_manager.body_pos_w[:, self.motion_hand_indices].reshape(-1, 3))


class motion_hand_obj_relative_pos_error2(RewardV2["HoiCommands"]):
    def __init__(
        self,
        weight: float,
        hand_body_names: list[str],
        track_var: bool = False,
    ):
        super().__init__(weight, track_var=track_var)
        self.hand_body_names = hand_body_names

    @override
    def _initialize(self, env):
        super()._initialize(env)
        self.body_indices, self.body_names = self.command_manager.robot.find_bodies(
            self.hand_body_names,
        )
        self.body_indices = torch.tensor(self.body_indices, device=self.device)
        self.motion_hand_indices = [self.command_manager.motion_body_names.index(name) for name in self.body_names]
        self.motion_hand_indices = torch.tensor(self.motion_hand_indices, device=self.device)
        
        if self.env.backend in ("isaac", "mjlab"):
            scene = self.env.scene
            self.marker = scene.create_sphere_marker(
                "/Visuals/Command/ref_hand_pos",
                (1.0, 0.0, 0.0),
                radius=0.02,
            )

    @override
    def _compute(self) -> torch.Tensor:
        cmd = self.command_manager
        n_hands = len(self.body_indices)

        ref_diff_w = cmd.body_pos_w[:, self.motion_hand_indices] - cmd.ref_obj_pos_w[:, None, :]
        ref_pos_obj = quat_rotate_inverse(
            cmd.ref_obj_quat_w[:, None, :].expand(-1, n_hands, -1),
            ref_diff_w,
        )

        sim_diff_w = cmd.robot_body_pos_w[:, self.body_indices] - cmd.obj_pos_w[:, None, :]
        sim_pos_obj = quat_rotate_inverse(
            cmd.obj_quat_w[:, None, :].expand(-1, n_hands, -1),
            sim_diff_w,
        )

        error2 = (ref_pos_obj - sim_pos_obj).square().sum(dim=-1).mean(dim=-1, keepdim=True)
        return - error2
    
    @override
    def debug_draw(self):
        if self.env.backend in ("isaac", "mjlab"):
            self.marker.visualize(self.command_manager.body_pos_w[:, self.motion_hand_indices].reshape(-1, 3))


class contact_reward(RewardV2["HoiCommands"]):
    def __init__(
        self,
        weight: float,
        sensor_name: str,
        hand_body_names: list[str],
        saturate_force: float = 5.0,
        track_var: bool = False,
    ):
        super().__init__(weight, track_var=track_var)
        self.sensor_name = sensor_name
        self.hand_body_names = hand_body_names
        self.saturate_force = float(saturate_force)

    @override
    def _initialize(self, env):
        super()._initialize(env)
        self.sensor = self.env.scene.sensors[self.sensor_name]
        self.sensor_body_indices, self.body_names = find_sensor_bodies(
            self.command_manager.robot, self.sensor, self.hand_body_names
        )
        self.motion_hand_indices = [self.command_manager.motion_body_names.index(x) for x in self.body_names]
        self.motion_hand_indices = torch.tensor(self.motion_hand_indices, device=self.device)

    @override
    def _compute(self) -> torch.Tensor:
        ref_label = self.command_manager.ref_contact_label[:, self.motion_hand_indices]
        if self.env.backend == "isaac":
            forces = self.sensor.data.net_forces_w[:, self.sensor_body_indices]
        else:
            forces = self.sensor.data.force[:, self.sensor_body_indices]
        sim_strength = (forces.norm(dim=-1) / self.saturate_force).clamp(0.0, 1.0)

        target = (ref_label > 0).float()
        mask = (ref_label != 0).float()
        error = (target - sim_strength).abs() * mask
        score = 1.0 - error
        reward = (score * mask).sum(dim=-1, keepdim=True) / mask.sum(
            dim=-1, keepdim=True
        ).clamp(min=1.0)
        return (1.-1.0*freedom(self.command_manager))*reward

from hoi1.commands.generated_bank import GeneratedMotionBank
from hoi1.commands.data import _resolve_motion_path

class generated_state_tracking(RewardV2["HoiCommands"]):
    def __init__(
        self,
        weight: float,
        bank_path: str,
        joint_std: float = 0.3,
        body_std: float = 0.08,
        root_std: float = 0.1,
        object_std: float = 0.08,
    ):
        super().__init__(weight)

        self.bank_path = _resolve_motion_path(bank_path)
        self.joint_std = float(joint_std)
        self.body_std = float(body_std)
        self.root_std = float(root_std)
        self.object_std = float(object_std)

    @override
    def _initialize(self, env):
        super()._initialize(env)

        cmd = self.command_manager
        self.bank = GeneratedMotionBank(
            self.bank_path,
            cmd.motion,
            self.device,
        )

        self.robot_body_ids, self.body_names = cmd.robot.find_bodies(
            self.bank.body_names,
            preserve_order=True,
        )
        self.robot_body_ids = torch.as_tensor(
            self.robot_body_ids, dtype=torch.long, device=self.device
        )

        self.motion_body_ids = torch.as_tensor(
            [cmd.motion_body_names.index(name) for name in self.body_names],
            dtype=torch.long,
            device=self.device,
        )

    @override
    def _compute(self):
        cmd = self.command_manager
        
        sample_ids = self.bank.sample_for_reference(cmd.clip_ids)

        frame_ids, valid = self.bank.generated_frame_index(
            cmd.time_steps,
            sample_ids,
        )

        # Select the generated state corresponding to the current
        # reference-local frame.
        batch = torch.arange(self.num_envs, device=self.device)

        joint_target = self.bank.seq["joint_pos_seq"][sample_ids, frame_ids]
        body_target = self.bank.seq["body_pos_w_seq"][sample_ids, frame_ids]
        root_target = self.bank.seq["root_pos_w_seq"][sample_ids, frame_ids]
        object_target = self.bank.seq["object_pos_w_seq"][sample_ids, frame_ids]

        # Generated targets are stored in motion world coordinates.
        origin = cmd.env.episode_origin

        body_target = body_target + origin[:, None, :]
        root_target = root_target + origin
        object_target = object_target + origin

        joint_error = (
            cmd.robot.data.joint_pos[:,cmd.motion_joint_ids] - joint_target
        ).square().mean(dim=-1, keepdim=True)

        body_error = (
            cmd.robot_body_pos_w[:, self.robot_body_ids] - body_target
        ).square().sum(dim=-1).mean(dim=-1, keepdim=True)

        root_error = (
            cmd.robot_anchor_pos_w - root_target
        ).square().sum(dim=-1, keepdim=True)

        object_error = (
            cmd.obj_pos_w - object_target
        ).square().sum(dim=-1, keepdim=True)

        reward = (
            torch.exp(-joint_error / self.joint_std**2)
            + torch.exp(-body_error / self.body_std**2)
            + torch.exp(-root_error / self.root_std**2)
            + torch.exp(-object_error / self.object_std**2)
        ) / 4.0

        fusion = getattr(cmd, "contact_fusion", None)
        if fusion is not None:
            donor, weight, target = fusion.contact_waypoint(sample_ids)
            ids = fusion.body_ids[fusion.contact_ids]
            actual = cmd.robot.data.body_link_pos_w[:, ids] - origin[:, None]
            mask = fusion.bank.contact_mask[donor]
            score = torch.exp(-(actual - target).square().sum(-1) / self.body_std**2)
            waypoint = (score * mask).sum(-1) / mask.sum(-1).clamp_min(1)
            reward = torch.lerp(reward, waypoint[:, None], (weight * mask.any(-1))[:, None])

        return (1.-1.0*freedom(self.command_manager))*reward * valid.float().unsqueeze(-1)

# class generated_contact_approach(RewardV2["HoiCommands"]):
#     def __init__(
#         self,
#         weight: float,
#         bank_path: str,
#         std: float = 0.5,
#     ):
#         super().__init__(weight)
#         self.bank_path = _resolve_motion_path(bank_path)
#         self.std = float(std)

#     @override
#     def _initialize(self, env):
#         super()._initialize(env)

#         cmd = self.command_manager
#         self.bank = GeneratedMotionBank(
#             self.bank_path,
#             cmd.motion,
#             self.device,
#         )

#         self.robot_ids, names = cmd.robot.find_bodies(
#             self.bank.contact_body_names,
#             preserve_order=True,
#         )
#         self.robot_ids = torch.as_tensor(
#             self.robot_ids, dtype=torch.long, device=self.device
#         )

#         self.body_ids = torch.as_tensor(
#             [cmd.motion_body_names.index(name) for name in names],
#             dtype=torch.long,
#             device=self.device,
#         )

#     @override
#     def _compute(self):
#         cmd = self.command_manager
#         sample_ids = self.bank.sample_for_reference(cmd.clip_ids)
        
#         frame_ids, valid = self.bank.generated_frame_index(
#             cmd.time_steps,
#             sample_ids,
#         )

#         target_vel = self.bank.seq["body_lin_vel_w_seq"][
#             sample_ids[:, None],
#             frame_ids[:, None],
#         ][:, 0, self.body_ids]

#         sim_vel = cmd.robot_body_lin_vel_w[:, self.robot_ids]

#         # Relative velocity to the object is the relevant quantity.
#         target_obj_vel = self.bank.seq["object_pos_w_seq"][
#             sample_ids, frame_ids
#         ]
#         sim_obj_vel = cmd.obj_lin_vel_w

#         target_rel_vel = target_vel - sim_obj_vel[:, None]
#         sim_rel_vel = sim_vel - sim_obj_vel[:, None]

#         error = (target_rel_vel - sim_rel_vel).square().sum(dim=-1)
#         reward = torch.exp(-error / self.std**2).mean(dim=-1, keepdim=True)

#         return reward * valid.float().unsqueeze(-1)


class goal_contact_reward(contact_reward):

    @override
    def _initialize(self, env):
        RewardV2._initialize(self, env)
        self.sensor = self.env.scene.sensors[self.sensor_name]
        self.sensor_body_indices, self.body_names = find_sensor_bodies(
            self.command_manager.robot, self.sensor, self.hand_body_names
        )
        body_to_motion = {name: i for i, name in enumerate(self.command_manager.motion_body_names)}
        self.goal_contact_indices = torch.tensor(
            [body_to_motion[name] for name in self.body_names], device=self.device
        )

    @override
    def _compute(self) -> torch.Tensor:
        target = self.command_manager.goal_target
        ref_label = target.contact[:, self.goal_contact_indices]
        if self.env.backend == "isaac":
            forces = self.sensor.data.net_forces_w[:, self.sensor_body_indices]
        else:
            forces = self.sensor.data.force[:, self.sensor_body_indices]
        sim_strength = (forces.norm(dim=-1) / self.saturate_force).clamp(0.0, 1.0)
        target_contact = (ref_label > 0).float()
        mask = (ref_label != 0).float()
        score = 1.0 - (target_contact - sim_strength).abs() * mask
        return (score * mask).sum(dim=-1, keepdim=True) / mask.sum(dim=-1, keepdim=True).clamp(min=1.0)


class feet_contact_pos(RewardV2["HoiCommands"]):

    namespace = "object_hoi"

    def __init__(
        self,
        weight,
        body_names: list[str],
    ):
        super().__init__(weight)
        self.body_names = body_names
    
    @override
    def _initialize(self, env):
        super()._initialize(env)
        self.robot = self.command_manager.robot
        self.contact_sensor: ContactSensor = self.env.scene.sensors["contact_forces"]
        self.body_indices, self.body_names = find_bodies(self.robot, self.body_names)
        self.body_indices = torch.tensor(self.body_indices, device=self.device)
        self.contact_sensor_body_indices, _ = find_sensor_bodies(
            self.robot, self.contact_sensor, self.body_names
        )
        self.contact_sensor_body_indices = torch.tensor(self.contact_sensor_body_indices, device=self.device)
        self.motion_body_indices = [self.command_manager.motion_body_names.index(name) for name in self.body_names]
        self.motion_body_indices = torch.tensor(self.motion_body_indices, device=self.device)

    @override
    def _compute(self) -> torch.Tensor:
        first_contact = self.contact_sensor.compute_first_contact(self.env.step_dt)[
            :, self.contact_sensor_body_indices
        ]
        reference_pos = self.command_manager.body_pos_w[:, self.motion_body_indices, :2]
        contact_pos = self.robot.data.body_link_pos_w[:, self.body_indices, :2]
        distance = (reference_pos - contact_pos).square().sum(dim=-1)
        rew = - (distance * first_contact).sum(dim=1, keepdim=True)
        active = first_contact.any(dim=1)
        return (1.-0.8*freedom(self.command_manager))*rew.reshape(self.num_envs, 1), active.reshape(self.num_envs, 1)


class joint_pos_limits(RewardV2["HoiCommands"]):
    def __init__(
        self,
        weight: float,
        joint_names: str = ".*",
        track_var: bool = False,
    ):
        super().__init__(weight, track_var=track_var)
        self.joint_names = joint_names

    @override
    def _initialize(self, env):
        super()._initialize(env)
        self.asset: Articulation = self.env.scene.articulations["robot"]
        self.joint_ids = torch.tensor(
            self.asset.find_joints(self.joint_names)[0], device=self.device
        )

    @override
    def _compute(self) -> torch.Tensor:
        out_of_limits = -(
            self.asset.data.joint_pos[:, self.joint_ids] - self.asset.data.soft_joint_pos_limits[:, self.joint_ids, 0]
        ).clip(max=0.0)
        out_of_limits += (
            self.asset.data.joint_pos[:, self.joint_ids] - self.asset.data.soft_joint_pos_limits[:, self.joint_ids, 1]
        ).clip(min=0.0)
        penalty = torch.sum(out_of_limits, dim=1, keepdim=True)
        return penalty.clamp(max=0.1)


class hand_opposition_reward(RewardV2["HoiCommands"]):
    """Encourage thumb–finger opposition relative to the object surface.

    For each fingertip (thumb + other fingers), find the nearest object-surface
    sample(s) and take the unit vector from that surface point to the tip
    ("bearing"). Per hand, score each non-thumb finger by how *anti-aligned*
    its bearing is with the thumb's::

        opposition = 0.5 * (1 - cos(thumb_bearing, finger_bearing))

    so ``0`` = same side of the object, ``1`` = opposite sides (pinch).

    Hands are gated by the reference contact label: a hand contributes only if
    any of its tip bodies are marked in contact in the motion. The per-env
    reward is the mean opposition over active (gated) hands.

    Args:
        thumb_body_name: Regex / name pattern for thumb tip bodies (one per hand).
        finger_body_name: Patterns for the opposing finger tip bodies; matches are
            partitioned evenly across hands in discovery order.
        num_nearest: Number of nearest surface points averaged for the bearing
            origin (smoother when ``> 1``).
    """

    def __init__(
        self,
        weight: float,
        thumb_body_name: str,
        finger_body_name: list[str],
        num_nearest: int = 1,
        track_var: bool = False,
    ):
        super().__init__(weight, track_var=track_var)
        self.thumb_body_name = thumb_body_name
        self.finger_body_name = finger_body_name
        self.num_nearest = int(num_nearest)

    @override
    def _initialize(self, env):
        super()._initialize(env)

        robot = self.command_manager.robot
        thumb_indices, thumb_names = robot.find_bodies(self.thumb_body_name)
        finger_indices, finger_names = robot.find_bodies(self.finger_body_name)

        num_hands = len(thumb_indices)

        num_fingers = len(finger_indices) // num_hands
        self.thumb_idx = torch.tensor(thumb_indices, device=self.device, dtype=torch.long)
        self.finger_idx = torch.tensor(
            finger_indices, device=self.device, dtype=torch.long
        ).reshape(num_hands, num_fingers)

        finger_names_by_hand = [
            finger_names[i * num_fingers : (i + 1) * num_fingers]
            for i in range(num_hands)
        ]
        tip_names_by_hand = [
            [thumb_names[i], *finger_names_by_hand[i]] for i in range(num_hands)
        ]
        motion_body_names = self.command_manager.motion_body_names
        self.motion_tip_idx = torch.tensor(
            [
                [motion_body_names.index(name) for name in hand_names]
                for hand_names in tip_names_by_hand
            ],
            device=self.device,
            dtype=torch.long,
        )

    @override
    def _compute(self) -> torch.Tensor:
        cmd = self.command_manager

        surface_obj = cmd.motion.surface.unsqueeze(0).expand(self.num_envs, -1, -1)
        surface_w = (
            quat_rotate(cmd.obj_quat_w[:, None, :], surface_obj)
            + cmd.obj_pos_w[:, None, :]
        )

        num_hands, num_fingers = self.finger_idx.shape
        tip_indices = torch.cat(
            [self.thumb_idx[:, None], self.finger_idx], dim=-1
        ).reshape(-1)
        tip_pos_w = cmd.robot_body_pos_w[:, tip_indices]

        distance = torch.cdist(tip_pos_w, surface_w)
        k = max(1, min(self.num_nearest, surface_w.shape[1]))
        nearest_idx = distance.topk(k, dim=-1, largest=False).indices
        env_idx = torch.arange(self.num_envs, device=self.device)[:, None, None]
        nearest_w = surface_w[env_idx, nearest_idx].mean(dim=-2)

        bearing = tip_pos_w - nearest_w
        unit_bearing = bearing / bearing.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        unit_bearing = unit_bearing.reshape(
            self.num_envs, num_hands, num_fingers + 1, 3
        )
        thumb_bearing = unit_bearing[:, :, :1]
        finger_bearing = unit_bearing[:, :, 1:]

        opposition = 0.5 * (
            1.0 - (thumb_bearing * finger_bearing).sum(dim=-1)
        )
        gate = (cmd.ref_contact_label[:, self.motion_tip_idx] > 0).any(dim=-1).float()
        reward = (opposition.mean(dim=-1) * gate).sum(dim=-1) / gate.sum(
            dim=-1
        ).clamp(min=1.0)
        return reward.unsqueeze(-1)
