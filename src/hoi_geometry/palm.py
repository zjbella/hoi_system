"""G1 Inspire hand commands, shared by the rollout bank and generated clips."""

import torch
import torch.nn.functional as F

BASE_NAMES = tuple(
    side + "_" + joint
    for side in ("L", "R")
    for joint in ("index_proximal", "pinky_proximal", "thumb_proximal_base")
)


def palm_normal(base):
    """Recover the palmar -X axis from three rigid joint origins, independent of flexion."""
    index, pinky, thumb = base.unbind(-2)
    span = F.normalize(index - pinky, dim=-1)
    forward = index - thumb
    forward = F.normalize(
        forward - (forward * span).sum(-1, keepdim=True) * span, dim=-1
    )
    # R is the reflection through local Z. Remove the thumb-base depth offset
    # using the fixed G1 Inspire MJCF attachment positions (metres).
    normal = torch.linalg.cross(forward, span) * base.new_tensor([[1.0], [-1.0]])
    return F.normalize(normal - 0.2576 * forward, dim=-1)


def descriptor(base, digits, center):
    # Shapes [...,2,3,3], [...,2,6,3], [...,2,3]. Signed thumb-to-fingers
    # vector preserves the opposition direction when rolling over the rim.
    thumb = digits[..., 1, :]
    closure = F.normalize(digits[..., 2:, :].mean(-2) - thumb, dim=-1, eps=1e-5)
    return torch.cat([palm_normal(base), thumb - center, closure], -1)


def align(base, digits, centers, rot, mirror):
    n = len(base)

    def turn(x):
        return (x.reshape(n, -1, 3)[None] @ rot[:, None]).reshape(len(rot), *x.shape)

    d = descriptor(turn(base), turn(digits), centers[:, :n])
    if mirror:
        d = torch.cat([d, d.flip(2) * d.new_tensor([1, -1, 1] * 3)], dim=1)
    return d.flatten(0, 1).contiguous()


def agreement(actual, target):
    a, t = (
        actual.reshape(*actual.shape[:-1], 3, 3),
        target.reshape(*target.shape[:-1], 3, 3),
    )
    cos = (a * t).sum(-1).clamp(-1, 1)
    err = (a[..., 1, :] - t[..., 1, :]).norm(dim=-1)
    close = torch.exp(-err / 0.045)
    return (
        0.35 * (1 + cos[..., 0]) * 0.5 + 0.35 * close + 0.30 * (1 + cos[..., 2]) * 0.5
    )


def shaping(actual, target, enabled, phase, loaded):
    # Give the largest guidance just before onset. After onset, require
    # a measured load on the requested part. No fixed "thumb up" preference.
    value = agreement(actual, target)
    ramp = ((phase + 20) / 20).clamp(0, 1)
    gate = torch.where(
        (phase < 0)[:, None],
        0.45 * ramp[:, None],
        loaded.float() * (1 - phase[:, None] / 20).clamp(0, 1),
    )
    return ((value - 0.5) * enabled * gate).sum(1) / enabled.sum(1).clamp_min(1)
