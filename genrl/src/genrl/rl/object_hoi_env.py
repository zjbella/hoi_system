"""object_hoi trajectory replay adapter used by flow RL.

The flow model emits a complete canonical motion clip.  This adapter executes
it frame by frame in object_hoi, records physical signals, and delegates score
construction to an injected trajectory reward.

The adapter is imported lazily so the normal genrl training path does not
require IsaacLab/MJLab to be installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from genrl.data.segments import (
    JOINT_POS,
    JOINT_VEL,
    OBJECT_POS,
    OBJECT_ROT,
    OBJECT_VEL,
    PELVIS_POS,
    PELVIS_ROT,
    PELVIS_VEL,
)
from genrl.data.weave import JOINT_NAMES
from genrl.rl.sim_rewards import MaxPenetrationReward, TrajectoryReward


class ObjectHoiRollout:
    """Replay generated clips and score named simulator signals."""

    def __init__(
        self,
        *,
        object_hoi_root: str | Path,
        active_adaptation_root: str | Path,
        backend: str,
        device: torch.device,
        target_z: float,
        num_envs: int,
        target_mode: str = "stationary",
        z_scale: float = 0.05,
        task_name: str = "G1HoiObj",
        motion_path: str | Path | None = None,
        cond_steps: int = 1,
        motion_hz: int = 10,
        trajectory_reward: TrajectoryReward | None = None,
    ) -> None:
        if backend not in {"mujoco", "mjlab", "isaac"}:
            raise ValueError(f"Unsupported object_hoi backend: {backend}")

        self.root = Path(object_hoi_root).resolve()
        self.aa_root = Path(active_adaptation_root).resolve()
        self.backend = backend
        self.device = device
        self.target_z = float(target_z)
        if target_mode not in {
            "penetration", "stationary", "fixed", "reference", "generated"
        }:
            raise ValueError(f"Unsupported target_mode: {target_mode}")
        self.target_mode = target_mode
        self.z_scale = float(z_scale)
        self.num_envs = int(num_envs)
        self.cond_steps = int(cond_steps)
        self.motion_hz = int(motion_hz)
        self.trajectory_reward = trajectory_reward
        if self.num_envs < 1:
            raise ValueError("num_envs must be positive")
        if self.z_scale <= 0:
            raise ValueError("z_scale must be positive")
        if self.cond_steps < 1 or self.motion_hz < 1:
            raise ValueError("cond_steps and motion_hz must be positive")
        if self.target_mode == "penetration" and self.trajectory_reward is None:
            self.trajectory_reward = MaxPenetrationReward(scale=self.z_scale)

        # active-adaptation registers all installed projects at startup.  Some
        # of those projects import IsaacLab utility modules even for a MuJoCo
        # run, so expose the checkout when it is present without making it a
        # genrl dependency.
        candidate_paths = [self.root / "src", self.aa_root]
        isaaclab_root = self.root.parent / "IsaacLab" / "source" / "isaaclab"
        if isaaclab_root.is_dir():
            candidate_paths.append(isaaclab_root)
        for path in candidate_paths:
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))

        import active_adaptation as aa
        from active_adaptation.utils.math import quat_from_matrix
        from omegaconf import OmegaConf

        self.quat_from_matrix = quat_from_matrix

        # The shared active-adaptation installation may have unrelated
        # projects enabled (for example FACET, which imports pxr/IsaacLab).
        # They are not needed for G1HoiObj and make a headless MJLab process
        # fail before the selected task is even constructed.
        aa.import_environment_projects = lambda: {}

        task_file = self.root / "cfg" / "task" / f"{task_name}.yaml"
        if not task_file.is_file():
            raise FileNotFoundError(task_file)
        task = OmegaConf.load(task_file)
        task.num_envs = self.num_envs
        # The RL loss uses this adapter's reward. Disable the large native
        # object_hoi reward stack so it cannot silently change the objective.
        task.reward = {}
        # Those takeover names refer to native reward terms, which are disabled
        # above.  Clear them to avoid a misleading warning during reset.
        if "command" in task and "mode_takeover_rewards" in task.command:
            task.command.mode_takeover_rewards = []
        task.max_episode_length = max(int(task.max_episode_length), 64)
        if self.target_mode == "penetration":
            task.sensors = task.get("sensors", {})
            task.sensors.object_ground_penetration = {
                "_target_": "contact_sensor",
                "entity": "object",
                "pattern": ".*",
                "secondary_entity": "terrain",
                "track_air_time": False,
                "history_length": 0,
                "fields": ["found", "dist"],
                "reduce": "mindist",
            }
            task.sensors.robot_object_penetration = {
                "_target_": "contact_sensor",
                "entity": "object",
                "secondary_entity": "robot",
                "secondary_pattern": ".*",
                "track_air_time": False,
                "history_length": 0,
                "fields": ["found", "dist"],
                "reduce": "mindist",
            }
        # Replay generated frames without actuator delay or smoothing.
        for action in task.input.action.actions:
            if "max_delay" in action:
                action.max_delay = 0
            if "alpha_range" in action:
                action.alpha_range = [1.0, 1.0]
        if motion_path is not None:
            task.command.motion_path = str(Path(motion_path).resolve())
        elif not Path(str(task.command.motion_path)).is_absolute():
            task.command.motion_path = str((self.root / task.command.motion_path).resolve())

        cfg = OmegaConf.create(
            {
                "backend": backend,
                "device": str(device),
                "headless": True,
                "app": {},
            }
        )
        aa.init(cfg, auto_rank=True)
        import hoi1  # noqa: F401  # registers G1/object components
        from active_adaptation.helpers import _ensure_backend_env_imported

        _ensure_backend_env_imported(backend)
        from active_adaptation.envs import _EnvBase

        if backend == "mujoco":
            env_device = "cpu"
            task.num_envs = 1
            self.num_envs = 1
            env_cls_name = "MujocoBackendEnv"
        else:
            env_device = str(device)
            env_cls_name = "MjlabBackendEnv" if backend == "mjlab" else "IsaacBackendEnv"
        env_cls = _EnvBase.registry[env_cls_name]
        self.env = env_cls(task, env_device, headless=True)
        self.env.set_seed(42)
        self.env.eval()
        self.env.reset()
        self.ground_contact = (
            self.env.scene.sensors["object_ground_penetration"]
            if self.target_mode == "penetration" else None
        )
        self.robot_object_contact = (
            self.env.scene.sensors["robot_object_penetration"]
            if self.target_mode == "penetration" else None
        )

        env_dt = float(getattr(self.env, "step_dt", task.sim.step_dt))
        ratio = 1.0 / (self.motion_hz * env_dt)
        self.steps_per_motion_frame = int(round(ratio))
        if abs(ratio - self.steps_per_motion_frame) > 1e-6:
            raise ValueError(
                f"motion_hz={self.motion_hz} is not aligned with env dt={env_dt}"
            )

        manager = self.env.action_manager
        managers = getattr(manager, "action_managers", [manager])
        if len(managers) != 1:
            raise ValueError("Expected one JointPosition action manager")
        self.joint_action = managers[0]
        if not hasattr(self.joint_action, "default_joint_pos"):
            raise TypeError("object_hoi task must use JointPosition")

        self.name_to_source = {name: i for i, name in enumerate(JOINT_NAMES)}
        self.action_indices = []
        for name in self.joint_action.joint_names:
            if name not in self.name_to_source:
                raise ValueError(f"Environment joint {name!r} is absent from Weave order")
            self.action_indices.append(self.name_to_source[name])
        self.action_indices = torch.tensor(self.action_indices, device=self.device)
        self.last_z = None

    def _rotation_quat(self, frame: torch.Tensor, rotation_slice: slice) -> torch.Tensor:
        """Project generated 6D columns to SO(3), then return wxyz."""
        rot6d = frame[..., rotation_slice]
        columns = torch.stack((rot6d[..., :3], rot6d[..., 3:]), dim=-1)
        left, _singular, right_h = torch.linalg.svd(columns, full_matrices=False)
        first_two = left @ right_h
        third = torch.linalg.cross(first_two[..., 0], first_two[..., 1], dim=-1)
        matrix = torch.stack(
            (first_two[..., 0], first_two[..., 1], third), dim=-1
        )
        return self.quat_from_matrix(matrix)

    @torch.no_grad()
    def _write_robot_frame(self, frame: torch.Tensor) -> None:
        """Kinematically replay one generated frame; keep the object dynamic."""
        frame = frame.to(self.env.device)
        command = self.env.command_manager
        pelvis_pos = frame[..., PELVIS_POS] + self.env.episode_origin
        zero_ang = torch.zeros(
            frame.shape[0], 3, device=self.env.device, dtype=frame.dtype
        )
        root_state = torch.cat(
            (
                pelvis_pos,
                self._rotation_quat(frame, PELVIS_ROT),
                frame[..., PELVIS_VEL],
                zero_ang,
            ),
            dim=-1,
        )
        command.robot.write_root_state_to_sim(root_state)

        source_indices = self.action_indices.to(self.env.device)
        command.robot.write_joint_state_to_sim(
            frame[..., JOINT_POS].index_select(-1, source_indices),
            frame[..., JOINT_VEL].index_select(-1, source_indices),
            joint_ids=self.joint_action.joint_ids,
        )

    @torch.no_grad()
    def _write_object_frame(self, frame: torch.Tensor) -> None:
        """Replay object pose kinematically for geometry/contact scoring.

        Position drift measured in this mode follows the supplied motion
        closely; it is not an independent test of free object dynamics.
        """
        frame = frame.to(self.env.device)
        zero_ang = torch.zeros(
            frame.shape[0], 3, device=self.env.device, dtype=frame.dtype
        )
        state = torch.cat(
            (
                frame[..., OBJECT_POS] + self.env.episode_origin,
                self._rotation_quat(frame, OBJECT_ROT),
                frame[..., OBJECT_VEL],
                zero_ang,
            ),
            dim=-1,
        )
        self.env.command_manager.object.write_root_state_to_sim(state)

    @torch.no_grad()
    def _reset_to_generated_frame(self, clips: torch.Tensor) -> torch.Tensor:
        """Put robot and object in the generated canonical frame-0 state.

        object_hoi otherwise resets every environment from a random clip in its
        own motion file.  Replaying joints from a different interpolated motion
        against that pelvis/object state creates immediate penetrations and a
        spurious 20 ms object jump.  The generated pelvis rotation is relative
        to its own frame 0 and therefore identity.  The object keeps the
        simulator reset orientation and root height because its mesh/root
        convention differs from Weave's.

        Returns the desired initial object z used by stationary/generated
        targets.
        """
        first = clips[:, 0].to(self.env.device)
        command = self.env.command_manager
        origin = self.env.episode_origin
        identity = torch.zeros(first.shape[0], 4, device=self.env.device, dtype=first.dtype)
        identity[:, 0] = 1.0
        zero_ang = torch.zeros(first.shape[0], 3, device=self.env.device, dtype=first.dtype)

        pelvis_pos = first[..., PELVIS_POS] + origin
        root_state = torch.cat(
            (pelvis_pos, identity, first[..., PELVIS_VEL], zero_ang), dim=-1
        )
        command.robot.write_root_state_to_sim(root_state)

        source_indices = self.action_indices.to(self.env.device)
        joint_pos = first[..., JOINT_POS].index_select(-1, source_indices)
        joint_vel = first[..., JOINT_VEL].index_select(-1, source_indices)
        command.robot.write_joint_state_to_sim(
            joint_pos,
            joint_vel,
            joint_ids=self.joint_action.joint_ids,
        )

        # Preserve object_hoi's reset root height and orientation.  Weave and
        # object_hoi use different mesh/root conventions, so writing Weave's
        # object z directly can leave the table floating; it then falls by a
        # nearly policy-independent amount and creates an impossible RL
        # objective.  Generated xy is still needed to align the robot/object
        # layout in the canonical frame.
        reset_object_pos = command.obj_pos_w.clone()
        object_pos = first[..., OBJECT_POS] + origin
        if self.target_mode == "penetration":
            object_quat = self._rotation_quat(first, OBJECT_ROT)
        else:
            object_pos[:, 2] = reset_object_pos[:, 2]
            object_quat = command.obj_quat_w.clone()
        object_state = torch.cat(
            (object_pos, object_quat, torch.zeros_like(first[..., OBJECT_VEL]), zero_ang),
            dim=-1,
        )
        command.object.write_root_state_to_sim(object_state)
        return object_pos[:, 2].clone()

    @torch.no_grad()
    def __call__(self, generated_physical: torch.Tensor) -> tuple[torch.Tensor, dict[str, object]]:
        if generated_physical.ndim != 3:
            raise ValueError(f"Expected [B,T,D], got {tuple(generated_physical.shape)}")
        clips = generated_physical.detach()
        if clips.shape[0] != self.num_envs:
            raise ValueError(
                f"Environment was built for {self.num_envs} clips, got {clips.shape[0]}. "
                "Set --batch-size equal to the environment batch size."
            )
        self.env.reset()
        desired_initial_z = self._reset_to_generated_frame(clips)
        # The Weave data and object_hoi mesh use slightly different object
        # root conventions (about 7.5 cm for smalltable).  Calibrate that
        # static offset once per reset; otherwise a supposedly perfect
        # reference motion gets a permanent reward penalty.
        env_initial_z = self.env.command_manager.obj_pos_w[:, 2].clone()
        ref_initial_z = self.env.command_manager.ref_obj_pos_w[:, 2].clone()
        z_offset = env_initial_z - ref_initial_z
        # The generator emits 10 Hz samples while object_hoi steps at 50 Hz.
        # Interpolate exactly as the GIF renderer does so a 10-frame clip spans
        # 0.9 seconds instead of being compressed into 0.18 seconds.
        sim_frames = (clips.shape[1] - 1) * self.steps_per_motion_frame + 1
        clips = F.interpolate(
            clips.transpose(1, 2), size=sim_frames, mode="linear", align_corners=True
        ).transpose(1, 2)
        generated_z = clips[..., OBJECT_POS][:, :, 2].to(self.env.device)
        generated_initial_z = generated_z[:, :1]
        frame_rewards = []
        frame_z = []
        frame_object_pos = []
        frame_targets = []
        frame_penetration = []
        frame_robot_object_penetration = []
        frame_robot_object_contact = []
        frame_raw_dist = []
        for frame_index, frame in enumerate(clips.transpose(0, 1)):
            # The generated motion includes a floating pelvis trajectory.  A
            # joint-only controller cannot reproduce it and turns this reward
            # into a balance/controller test. Replay the robot kinematically.
            # Penetration mode also writes the object's generated pose every
            # frame so contacts score motion geometry, not free dynamics.
            self._write_robot_frame(frame)
            if self.target_mode == "penetration":
                self._write_object_frame(frame)
            q = frame[..., JOINT_POS].to(self.env.device)
            q = q.index_select(-1, self.action_indices.to(self.env.device))
            default = self.joint_action.default_joint_pos
            scaling = self.joint_action.action_scaling
            action = (q - default) / scaling.clamp_min(1e-6)
            from tensordict import TensorDict
            td = TensorDict(
                {"action": action},
                batch_size=[self.num_envs],
                device=self.env.device,
            )
            self.env.step(td)
            z = self.env.command_manager.obj_pos_w[:, 2]
            if self.target_mode == "penetration":
                contact = self.ground_contact.data
                raw_dist = contact.dist
                if raw_dist is None:
                    raise RuntimeError("object-ground contact sensor returned no distance")
                found = contact.found
                if found is not None:
                    raw_dist = torch.where(found > 0, raw_dist, torch.zeros_like(raw_dist))
                penetration = (-raw_dist).clamp_min(0).amax(dim=1)
                robot_contact = self.robot_object_contact.data
                robot_dist = robot_contact.dist
                robot_found = robot_contact.found
                if robot_dist is None or robot_found is None:
                    raise RuntimeError("robot-object sensor requires found and dist")
                robot_dist = torch.where(robot_found > 0, robot_dist, torch.zeros_like(robot_dist))
                frame_robot_object_penetration.append((-robot_dist).clamp_min(0).amax(dim=1))
                frame_robot_object_contact.append((robot_found > 0).any(dim=1).float())
                frame_z.append(z)
                frame_object_pos.append(self.env.command_manager.obj_pos_w.clone())
                frame_penetration.append(penetration)
                frame_raw_dist.append(raw_dist.amin(dim=1))
                frame_rewards.append(
                    torch.exp(-((penetration / self.z_scale).square()))
                )
                continue
            if self.target_mode == "stationary":
                target = desired_initial_z
            elif self.target_mode == "reference":
                target = self.env.command_manager.ref_obj_pos_w[:, 2] + z_offset
            elif self.target_mode == "generated":
                target = desired_initial_z + (
                    generated_z[:, frame_index] - generated_initial_z[:, 0]
                )
            else:
                target = torch.full_like(z, self.target_z) + z_offset
            frame_z.append(z)
            frame_targets.append(target)
            # Legacy z-target modes use a positive bounded score.
            frame_rewards.append((-((z - target) / self.z_scale).square()).exp())

        frame_rewards_tensor = torch.stack(frame_rewards, dim=1).to(clips.device)
        z_tensor = torch.stack(frame_z, dim=1).to(clips.device)
        reward_start = min(
            (self.cond_steps - 1) * self.steps_per_motion_frame + 1,
            frame_rewards_tensor.shape[1] - 1,
        )
        if self.target_mode == "penetration":
            penetration = torch.stack(frame_penetration, dim=1).to(clips.device)
            robot_penetration = torch.stack(frame_robot_object_penetration, dim=1).to(clips.device)
            robot_contact = torch.stack(frame_robot_object_contact, dim=1).to(clips.device)
            object_pos = torch.stack(frame_object_pos, dim=1).to(clips.device)
            position_drift = (object_pos - object_pos[:, :1]).norm(dim=-1)
            raw_dist = torch.stack(frame_raw_dist, dim=1).to(clips.device)
            scored_penetration = penetration[:, reward_start:]
            assert self.trajectory_reward is not None
            reward_output = self.trajectory_reward(
                {
                    "ground_penetration": scored_penetration,
                    "object_z": z_tensor[:, reward_start:],
                    "object_position_drift": position_drift[:, reward_start:],
                    "robot_object_penetration": robot_penetration[:, reward_start:],
                    "robot_object_contact": robot_contact[:, reward_start:],
                }
            )
            info = {
                **reward_output.metrics,
                # Keep contact diagnostics independent of the selected
                # trajectory reward, so stationary-object checkpoints can be
                # compared for ground clearance as well as position drift.
                "ground_penetration_mean_m": scored_penetration.mean().item(),
                "ground_penetration_max_per_clip_mean_m": (
                    scored_penetration.amax(dim=1).mean().item()
                ),
                "ground_penetration_success_rate_5mm": (
                    scored_penetration.amax(dim=1) < 0.005
                ).float().mean().item(),
                "generated_position_drift_mean_m": (
                    clips[..., OBJECT_POS] - clips[:, :1, OBJECT_POS]
                ).norm(dim=-1)[:, reward_start:].mean().item(),
                "ground_contact_raw_dist_min": raw_dist.min().item(),
                "ground_contact_raw_dist_max": raw_dist.max().item(),
                "object_z_mean": z_tensor.mean().item(),
                "object_z_std": z_tensor.std(unbiased=False).item(),
                "env_reward_mean": reward_output.terminal.mean().item(),
                "reward_start_sim_frame": reward_start,
                "_ground_penetration": scored_penetration,
                "_frame_rewards": reward_output.per_frame,
            }
            return reward_output.terminal, info
        target_tensor = torch.stack(frame_targets, dim=1).to(clips.device)
        abs_error = (z_tensor - target_tensor).abs()
        # Frames through the pinned prefix are not actor-controllable.  Keep
        # the initial error as a diagnostic, but train and score success only
        # after interpolation starts moving away from the last pinned frame.
        controllable_error = abs_error[:, reward_start:]
        controllable_rewards = frame_rewards_tensor[:, reward_start:]
        info = {
            "object_z_mean": z_tensor.mean().item(),
            "object_z_std": z_tensor.std(unbiased=False).item(),
            "object_z_error": controllable_error.mean().item(),
            "object_z_max_error": controllable_error.max().item(),
            # Keep one fixed metric. z_scale is a shaping width, not a
            # universal success threshold.
            "object_z_success_rate": (
                controllable_error.mean(dim=1) < 0.05
            ).float().mean().item(),
            "env_reward_mean": controllable_rewards.mean().item(),
            "reward_start_sim_frame": reward_start,
            "object_z_initial_error": abs_error[:, 0].mean().item(),
            "object_z_final_error": abs_error[:, -1].mean().item(),
            # Train consumes this tensor before scalar logging.
            "_frame_rewards": controllable_rewards,
        }
        return controllable_rewards.mean(dim=1), info


# Backwards compatibility for existing launch scripts/checkpoints.
ObjectHoiZRollout = ObjectHoiRollout
