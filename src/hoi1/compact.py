"""Contact command projection. All positions are expressed in current object axes."""

import torch
import torch.nn.functional as F


def hand_axes(fingers, wrist):
    # Two *polar* vectors, so reflection is just y negation plus a side swap.
    forward = F.normalize(fingers.mean(-2) - wrist, dim=-1, eps=1e-5)
    opposition = fingers[..., :2, :].mean(-2) - fingers[..., 2:, :].mean(-2)
    # Preserve aperture instead of normalizing a near-zero vector.
    return forward, opposition


def compact(detail):
    """9 extra values per hand. Geometry at touch and wrist approach in the preceding 0.2 s."""
    d = detail.unflatten(-1, (3, 33))
    f = d[..., -1, 6:24].unflatten(-1, (6, 3))
    forward, opp = hand_axes(f, d[..., -1, :3])
    step = d[..., -1, :3] - d[..., -2, :3]
    return torch.cat((forward, opp, step), -1)
