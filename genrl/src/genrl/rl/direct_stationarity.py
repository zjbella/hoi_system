"""Differentiable object-stillness objective through a frozen flow sampler."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from genrl.data.segments import OBJECT_POS, OBJECT_ROT, _rot6d_to_matrix_torch


def sample_with_grad(flow, policy, source, prefix, geom, steps: int):
    """Euler sample with activation recomputation at each flow step."""
    x = source.clone()
    cond_steps = prefix.shape[1]
    x = torch.cat((prefix, x[:, cond_steps:]), dim=1)
    times = flow.time_grid(steps, x.device, x.dtype)
    anchors = []
    for i in range(len(times) - 1):
        t = times[i].expand(x.shape[0])
        dt = times[i + 1] - times[i]

        def step(state, t=t, dt=dt):
            velocity = flow._pinned_velocity(state, t, geom, cond_steps)
            residual = policy(state, t, geom, cond_steps)
            next_state = state + dt * (velocity + residual)
            penalty = residual[:, cond_steps:, policy.action_mask.bool()].square().mean()
            gain = getattr(policy, "endpoint_gain", None)
            if gain is not None:
                remaining = (times[-1] - t).view(-1, 1, 1)
                pos = state[:, cond_steps:, OBJECT_POS]
                prediction = pos + remaining * (velocity + residual)[:, cond_steps:, OBJECT_POS]
                correction = gain.tanh() * (prefix[:, :1, OBJECT_POS] - prediction)
                next_state[:, cond_steps:, OBJECT_POS] += dt / remaining * correction
                penalty = penalty + correction.square().mean()
            next_state = torch.cat((prefix, next_state[:, cond_steps:]), dim=1)
            return next_state, penalty

        x, anchor = (
            checkpoint(step, x, use_reentrant=False)
            if torch.is_grad_enabled() else step(x)
        )
        anchors.append(anchor)
    return x, torch.stack(anchors).mean()


def object_stillness_loss(generated, std, scale: float, motion_hz: int = 10,
                          playback_hz: int = 50):
    """Mean physical xyz displacement from frame 0 at playback frame rate."""
    if scale <= 0 or playback_hz % motion_hz:
        raise ValueError("scale must be positive and playback_hz divisible by motion_hz")
    pos = generated[..., OBJECT_POS] * std[..., OBJECT_POS]
    frames = (pos.shape[1] - 1) * (playback_hz // motion_hz) + 1
    pos = F.interpolate(pos.transpose(1, 2), size=frames,
                        mode="linear", align_corners=True).transpose(1, 2)
    return (pos[:, 1:] - pos[:, :1]).norm(dim=-1).mean(dim=1) / scale


def polar_columns(columns):
    """Thin polar factor using the closed-form square root of a 2x2 Gram matrix."""
    first, second = columns.unbind(-1)
    a = first.square().sum(-1)
    b = (first * second).sum(-1)
    d = second.square().sum(-1)
    det_root = torch.linalg.cross(first, second).norm(dim=-1).clamp_min(1e-8)
    denom = (det_root * (a + d + 2 * det_root).sqrt()).unsqueeze(-1)
    return torch.stack((((d + det_root)[..., None]*first - b[..., None]*second)/denom,
                        ((a + det_root)[..., None]*second - b[..., None]*first)/denom), -1)


def support_height(physical, anchor, vertices, frames):
    """Lowest rotated vertex relative to the object's origin at sensor times."""
    rot = physical[..., OBJECT_ROT].unflatten(-1, (2, 3)).transpose(-1, -2)
    cols = _rot6d_to_matrix_torch(anchor[:, 6:])[:, None] @ polar_columns(rot)
    raw = F.interpolate(cols.flatten(-2).transpose(1, 2), size=frames,
                        mode="linear", align_corners=True).transpose(1, 2)
    first, second = polar_columns(raw.unflatten(-1, (3, 2))).unbind(-1)
    third = torch.linalg.cross(first, second)
    vertical = torch.stack((first[..., 2], second[..., 2], third[..., 2]), -1)
    return (vertical @ vertices.T).amin(-1)[:, 1:]


def contact_penetration_loss(generated, std, measured_depth, scale: float,
                             playback_hz: int = 50, motion_hz: int = 10, *, tail_fraction=1., support=None):
    """Sensor depth with a local vertical-translation gradient approximation."""
    z = generated[..., OBJECT_POS.start + 2] * std[..., OBJECT_POS.start + 2]
    frames = (z.shape[1] - 1) * (playback_hz // motion_hz) + 1
    z = F.interpolate(z[:, None], size=frames, mode="linear",
                      align_corners=True)[:, 0, 1:]
    depth = measured_depth.detach()
    if z.shape != depth.shape:
        raise ValueError(f"Expected sensor depth {z.shape}, got {depth.shape}")
    height = z if support is None else z + support
    proxy = depth - (height - height.detach()) * (depth > 0)
    if tail_fraction < 1:
        proxy = proxy.topk(math.ceil(proxy.shape[1] * tail_fraction), dim=1).values
    return proxy.mean(dim=1) / scale
