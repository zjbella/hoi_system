"""Optional teacher-only arm and hand posture target, default twelve digit drivers.

The reference supplies positions, not motor torques. A soft imitation target
leaves the PD policy free to choose different motor targets under load. This
module never overwrites actions or changes the inference network. It does
not prescribe which side of the object a hand should touch.
"""

import torch
from torch.nn.functional import smooth_l1_loss

DIGITS = tuple(
    f"{side}_{digit}_joint"
    for side in ("L", "R")
    for digit in (
        "thumb_proximal_yaw",
        "thumb_proximal_pitch",
        "index_proximal",
        "middle_proximal",
        "ring_proximal",
        "pinky_proximal",
    )
)


ARMS = tuple(
    f"{side}_{part}_joint"
    for side in ("left", "right")
    for part in (
        "shoulder_pitch",
        "shoulder_roll",
        "shoulder_yaw",
        "elbow",
        "wrist_roll",
        "wrist_pitch",
        "wrist_yaw",
    )
)
DRIVERS = {"digits": DIGITS, "arms": ARMS, "all": ARMS + DIGITS}


class DigitTarget:
    """Read only at collection time, never in player or student inference."""

    def __init__(self, env, scope="digits"):
        drivers = DRIVERS[scope]
        self.c = env.command_manager
        (self.motor,) = env.action_manager.action_managers
        if len(self.motor.joint_names) != env.action_spec.shape[-1]:
            raise ValueError("Requires one joint position action per driver")
        self.action = [self.motor.joint_names.index(k) for k in drivers]
        self.ref = [self.c.motion.joint_names.index(k) for k in drivers]
        self.scale = self.motor.action_scaling[self.action]
        if not (self.scale > 0).all():
            raise ValueError("Invalid finger action scales")

    @torch.no_grad()
    def __call__(self, action):
        # 2 ticks (40 ms) ahead, already in the Teacher's privileged horizon.
        index = self.c._future_frame_idx[:, 1]
        q = self.c.motion.joint_pos[index][:, self.ref]
        offset = self.motor.default_joint_pos[:, self.action]
        assert q.shape[0] == action.shape[0]
        return (q - offset) / self.scale

    def loss(self, mean, targets, valid):
        # Augmented rows have no on-policy labels. Use only the original rows.
        n = len(valid)
        m = mean[:n, self.action]
        v = smooth_l1_loss(m, targets[:n], beta=0.5, reduction="none")
        return (v.mean(-1, True) * valid).sum() / valid.sum().clamp_min(1)
