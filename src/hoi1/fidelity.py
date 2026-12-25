"""Table-specific geometry. Link origins approximate the hand, not contact manifold points."""

import torch
import torch.nn.functional as F


def face(p):
    # closest box face, including underside, in the asset's local axes
    mid = p.new_tensor([0.000812, -0.001003, -0.01437])
    half = p.new_tensor([0.17848, 0.18399, 0.01563])
    v = p - mid
    idx = (v.abs() - half).argmax(-1)
    return (idx[..., None] == torch.arange(3, device=p.device)).float() * v.sign()


def describe(fingers, center, paths):
    # six ordered link offsets, last 300ms displacement and surface normal
    return torch.cat(
        (
            (fingers - center[:, :, None]).flatten(2),
            paths[:, -1] - paths[:, -4],
            face(center),
        ),
        2,
    )


def verify(pos, touch, center, desc, on):
    target = desc[..., :18].reshape_as(pos)
    rel = pos - center[:, :, None]
    normal = desc[..., 21:24]
    axial = (rel * normal[:, :, None]).sum(-1)
    tangent = (rel - axial[..., None] * normal[:, :, None]).norm(dim=-1)
    # A force on the opposite side of a 31mm slab does not count.
    valid = touch & (axial >= -0.010) & (axial <= 0.045) & (tangent < 0.055)
    shape = (rel - target).norm(dim=-1).mean(-1)

    def axis(x):
        return F.normalize(x[:, :, 2:].mean(2) - x[:, :, :2].mean(2), dim=-1, eps=0.001)

    cosine = (axis(rel) * axis(target)).sum(-1)
    ok = valid.any(-1) & (shape < 0.08) & (cosine > 0.35)
    score = (
        0.45 * torch.exp(-shape / 0.065)
        + 0.2 * (cosine + 1) / 2
        + 0.35 * valid.float().amax(-1)
    )
    return ((ok | ~on).all(-1) & on.any(-1)), (score * on).sum(-1) / on.sum(
        -1
    ).clamp_min(1)


def progress(r):
    return 1.0 if r.paired else min(1.0, r.ticks / r.budget)
