"""Teacher-only finger observations and per-hand tracking for the z-up Weave table."""

import torch
from active_adaptation.envs.mdp.observations.base import ObservationV2
from active_adaptation.envs.mdp.rewards.base import RewardV2
from active_adaptation.utils.math import (
    quat_conjugate,
    quat_mul,
    quat_rotate_inverse,
    matrix_from_quat,
)
from active_adaptation.utils.symmetry import SymmetryTransform
from .observations import ROT6_MIRROR
from .hand_request import freedom

DIGITS = (
    "thumb_intermediate",
    "thumb_distal",
    "index_intermediate",
    "middle_intermediate",
    "ring_intermediate",
    "pinky_intermediate",
)
NAMES = tuple(f"{side}_{digit}" for side in ("L", "R") for digit in DIGITS)


def relative(obj, q, p, r):
    orient = q.unsqueeze(-2).expand_as(r)
    return (
        quat_rotate_inverse(orient, p - obj.unsqueeze(-2)),
        quat_mul(quat_conjugate(orient), r),
    )


class future_finger_reference(ObservationV2):
    """Two privileged frames; never part of the student command."""

    def _initialize(self, env):
        super()._initialize(env)
        self.ids = [
            self.command_manager.motion_body_names.index(name) for name in NAMES
        ]

    def compute(self):
        c = self.command_manager
        ix = c._future_frame_idx[:, [0, 2]]
        motion = c.motion
        p, q = relative(
            motion.object_pos_w[ix],
            motion.object_quat_w[ix],
            motion._body_pos_w[ix][:, :, self.ids],
            motion._body_quat_w[ix][:, :, self.ids],
        )
        contact = (motion.contact_label[ix][:, :, self.ids] > 0).float()
        return torch.cat(
            (p, matrix_from_quat(q)[..., :2].flatten(-2), contact[..., None]), -1
        ).flatten(1)

    def symmetry_transform(self):
        perm = torch.arange(240).view(2, 2, 6, 10).flip(1).flatten()
        sign = torch.tensor([1.0, -1.0, 1.0, *ROT6_MIRROR, 1.0]).repeat(24)
        return SymmetryTransform(perm, sign)


def grip_scores(target, actual, label, rotation_dot, force, patch):
    """Dense approach, target orientation and loaded contact on the demonstrated side.

    Source data contain link origins, not surface centroids. Leave a dead band
    near the tabletop and do not require a low contact for demonstrated pushes.
    """
    gap2 = (target - actual).square().sum(-1)
    coarse = 1 / (1 + gap2 / 0.16**2)
    fine = torch.exp(-gap2 / 0.045**2)
    orientation = rotation_dot.square().clamp(max=1)
    positive = label > 0
    useful = positive.reshape(-1, 2, 6)
    active = useful.any(-1)
    by_hand = (0.55 * coarse + 0.30 * fine + 0.15 * orientation * coarse).reshape(
        -1, 2, 6
    )
    # Track both hands during approach. Once engaged, weight the intended hand
    # and the marked fingers of that hand rather than pooling across the robot.
    weights = 1.0 + 2.0 * useful
    score = (by_hand * weights).sum(-1) / weights.sum(-1)
    hand_weights = torch.where(
        active.any(1, keepdim=True), active.float(), torch.ones_like(score)
    )
    pose = (score * hand_weights).sum(-1) / hand_weights.sum(-1).clamp_min(1)
    valid = torch.isfinite(patch).all(-1) & (force > 1.0)
    patch = torch.nan_to_num(patch)
    precision = torch.exp(-(patch - target).square().sum(-1) / 0.055**2)
    low = target[..., 2] < -0.010
    high = target[..., 2] > 0.005
    side = (~low | (patch[..., 2] < -0.006)) & (~high | (patch[..., 2] > -0.010))
    loaded = (precision * valid * side * (force / 4).clamp(0, 1)).reshape(-1, 2, 6)
    per_hand = (loaded * useful).sum(-1) / useful.sum(-1).clamp_min(1)
    engagement = (per_hand * active).sum(1) / active.sum(1).clamp_min(1)
    return pose, engagement


class reference_grip(RewardV2):
    def __init__(self, weight: float):
        super().__init__(weight)

    def _initialize(self, env):
        super()._initialize(env)
        c = self.command_manager
        self.ids = [c.motion_body_names.index(name) for name in NAMES]
        self.robot_ids = [c.robot.body_names.index(name) for name in NAMES]
        self.sensors = [env.scene.sensors[f"hand_obj_{i}"] for i in range(12)]

    def _compute(self):
        c = self.command_manager
        if tuple(c.hand_request.names) != NAMES:
            raise ValueError("The bank and sensor finger orders disagree")
        target, q = relative(
            c.ref_obj_pos_w,
            c.ref_obj_quat_w,
            c.body_pos_w[:, self.ids],
            c.body_quat_w[:, self.ids],
        )
        actual, r = relative(
            c.obj_pos_w,
            c.obj_quat_w,
            c.robot_body_pos_w[:, self.robot_ids],
            c.robot_body_quat_w[:, self.robot_ids],
        )
        patch = torch.stack([s.data.contact_pos_w[:, 0, 0] for s in self.sensors], 1)
        patch = quat_rotate_inverse(
            c.obj_quat_w[:, None].expand_as(q), patch - c.obj_pos_w[:, None]
        )
        force = torch.stack(
            [s.data.force_matrix_w[:, 0, 0] for s in self.sensors], 1
        ).norm(dim=-1)
        pose, touch = grip_scores(
            target,
            actual,
            c.ref_contact_label[:, self.ids],
            (q * r).sum(-1),
            force,
            patch,
        )
        return (1 - freedom(c)) * (0.58 * pose + 0.42 * touch)[:, None]


class reference_hand_tracking(RewardV2):
    """Finger pose in each wrist frame, wrist pose in object frame, and load from the table."""

    def __init__(self, weight: float, pose_only: bool = False):
        super().__init__(weight)
        self.pose_only = pose_only

    def _initialize(self, env):
        super()._initialize(env)
        c = self.command_manager
        links = ["left_wrist_yaw_link", "right_wrist_yaw_link", *NAMES]
        self.ref = [c.motion_body_names.index(n) for n in links]
        self.sim = [c.robot.body_names.index(n) for n in links]
        self.filtered = [env.scene.sensors[f"hand_obj_{i}"] for i in range(12)]

    @staticmethod
    def parts(obj, quat, p, q):
        w, r = relative(obj, quat, p[:, :2], q[:, :2])
        # relative() accepts one parent per group.
        f, u = relative(
            p[:, :2].reshape(-1, 3),
            q[:, :2].reshape(-1, 4),
            p[:, 2:].reshape(-1, 6, 3),
            q[:, 2:].reshape(-1, 6, 4),
        )
        return w, r, f.reshape(-1, 2, 6, 3), u.reshape(-1, 2, 6, 4)

    def _compute(self):
        c = self.command_manager
        w, r, f, u = self.parts(
            c.ref_obj_pos_w,
            c.ref_obj_quat_w,
            c.body_pos_w[:, self.ref],
            c.body_quat_w[:, self.ref],
        )
        x, s, g, v = self.parts(
            c.obj_pos_w,
            c.obj_quat_w,
            c.robot_body_pos_w[:, self.sim],
            c.robot_body_quat_w[:, self.sim],
        )

        def pos(a, b, std):
            return torch.exp(-(a - b).square().sum(-1) / std**2)

        def ori(a, b, std):
            theta = 2 * (a * b).sum(-1).abs().clamp(0, 1).acos()
            return torch.exp(-theta.square() / std**2)

        wrist = 1.2 * pos(w, x, 0.20) + ori(r, s, 0.40)
        fingers = 0.3 * (pos(f, g, 0.10) + ori(u, v, 0.40)).mean(-1)
        goal = (c.ref_contact_label[:, self.ref[2:]] > 0).view(-1, 2, 6)
        if self.pose_only:
            # Dense kinematic supervision is separate from measured load.
            ref = quat_rotate_inverse(
                c.ref_obj_quat_w[:, None].expand(-1, 12, -1),
                c.body_pos_w[:, self.ref[2:]] - c.ref_obj_pos_w[:, None],
            )
            sim = quat_rotate_inverse(
                c.obj_quat_w[:, None].expand(-1, 12, -1),
                c.robot_body_pos_w[:, self.sim[2:]] - c.obj_pos_w[:, None],
            )
            scale = 1.0 + 2.0 * goal
            precise = (pos(ref, sim, 0.055).view(-1, 2, 6) * scale).sum(-1) / scale.sum(
                -1
            )
            return (1.0 - freedom(c)) * (wrist + fingers + precise).mean(
                -1, keepdim=True
            )
        force = torch.stack(
            [a.data.force_matrix_w[:, 0, 0].norm(dim=-1) for a in self.filtered], 1
        ).view(-1, 2, 6)
        # No required grasp direction. A push, an edge grasp or a leg grasp follows the reference.
        coverage = (goal * (force / 3).clamp(0, 1)).sum(-1) / goal.sum(-1).clamp_min(1)
        actual = (force > 1).any(-1)
        hand_match = torch.where(
            goal.any(-1), 0.5 * actual.float() + 0.5 * coverage, -0.15 * actual.float()
        )
        value = (wrist + fingers + 1.5 * hand_match).mean(-1, keepdim=True)
        return (1.0 - freedom(c)) * value


class reference_opposition(RewardV2):
    """Optional teacher ablation. Reference-conditioned contact shape around the rim."""

    def __init__(
        self, weight: float, arrival_weight: float = 0.0, strict_load: bool = False,
        closure_frames: int = 0, release_frames: int = 5,
    ):
        super().__init__(weight)
        self.strict_load = strict_load
        if closure_frames < 0 or (closure_frames and not strict_load):
            raise ValueError("Timed closure requires table-filtered contact")
        self.closure_frames = closure_frames
        self.release_frames = release_frames
        self.pulse = None
        if strict_load and arrival_weight:
            raise ValueError("Keep motion shaping separate from contact")
        self.arrival_weight = float(arrival_weight)

    def _initialize(self, env):
        super()._initialize(env)
        import numpy as np
        import trimesh

        from .commands.data import object_assets_dir

        c = self.command_manager
        mesh = trimesh.load(
            object_assets_dir / c.motion.object_name / (c.motion.object_name + ".obj"),
            force="mesh",
        )
        self.boxes = torch.as_tensor(
            np.stack([part.bounds for part in mesh.split(only_watertight=False)]),
            device=self.device,
            dtype=torch.float32,
        )
        self.ref = [c.motion_body_names.index(n) for n in NAMES]
        self.sim = [c.robot.body_names.index(n) for n in NAMES]
        self.filtered = [env.scene.sensors[f"hand_obj_{i}"] for i in range(12)]

        if self.closure_frames:
            from .opposition import ContactPulse
            self.pulse = ContactPulse(
                self.num_envs, self.device, self.closure_frames, self.release_frames
            )
        if self.arrival_weight:
            from .opposition import hand_onsets

            label = c.motion.contact_label[:, self.ref].gt(0).view(-1, 2, 6)
            self.starts = hand_onsets(label, c.motion.clip_lengths)

    def reset(self, env_ids, tensordict):
        if self.pulse is not None:
            self.pulse.reset(env_ids)

    def _compute(self):
        from .opposition import arrival, match

        c = self.command_manager

        def local(p, origin, q):
            return quat_rotate_inverse(
                q[:, None].expand(-1, 12, -1), p - origin[:, None]
            ).reshape(-1, 2, 6, 3)

        y = local(c.body_pos_w[:, self.ref], c.ref_obj_pos_w, c.ref_obj_quat_w)
        labels = (c.ref_contact_label[:, self.ref] > 0).reshape(-1, 2, 6)
        force = (
            torch.stack([a.data.force_matrix_w[:, 0, 0] for a in self.filtered], 1)
            .norm(dim=-1)
            .reshape(-1, 2, 6)
        )
        if self.strict_load:
            from .opposition import loaded_surface

            patches = torch.stack(
                [a.data.contact_pos_w[:, 0, 0] for a in self.filtered], 1
            )
            value = loaded_surface(
                y, labels, force, local(patches, c.obj_pos_w, c.obj_quat_w), self.boxes,
                pulse=self.pulse, frame=self.env.episode_length_buf,
            )
            return (1.0 - freedom(c)) * value[:, None]
        # Historical diagnostic, preserve 5-point behavior for archived runs.
        labels[:, :, 1] |= labels[:, :, 0]
        x = local(c.robot_body_pos_w[:, self.sim], c.obj_pos_w, c.obj_quat_w)[:, :, 1:]
        y = y[:, :, 1:]
        v = match(x, y, labels[:, :, 1:], force[:, :, 1:], self.boxes)
        if self.arrival_weight:
            v = v + self.arrival_weight * arrival(
                x, y, self.starts[c.clip_ids], c.time_steps
            )
        return (1.0 - freedom(c)) * v[:, None]
