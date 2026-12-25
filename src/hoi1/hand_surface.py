"""Sparse contact-side guidance for G1 Inspire hands.

All vectors are polar vectors. The handedness swap is applied *after* the
table's yaw symmetry, with no object-frame translation applied to directions.
"""

import torch
from active_adaptation.utils.math import quat_rotate, quat_rotate_inverse
from torch.nn.functional import normalize


def flexion_axes(device):
    # Joint axis cross link-to-child displacement, projected onto local xy.
    # Thumbs have different link frames. Other fingers curl towards local -x.
    left = torch.tensor(
        [[-0.010156, -0.020248, 0], [-0.015608, -0.015910, 0]] + [[-1, 0, 0]] * 4,
        device=device,
        dtype=torch.float32,
    )
    return normalize(torch.cat([left, left * left.new_tensor([1, -1, 1])]), dim=-1)


def group_directions(d):
    """Mean of four finger directions and separate thumb direction per hand."""
    h = d.reshape(-1, 2, 6, 3)
    return normalize(torch.stack([h[:, :, 2:].mean(2), h[:, :, :2].mean(2)], 2), dim=-1)


def targets(quat_obj, axes, rotations, mirrored):
    # contact_quat_obj from the bank is wxyz. Row vector convention for rotations.
    link = quat_rotate(quat_obj, axes.expand_as(quat_obj[..., 1:]))
    d = group_directions(link)
    y = (d.flatten(1, 2)[None] @ rotations[:, None]).reshape(
        len(rotations), -1, 2, 2, 3
    )
    if mirrored:
        y = torch.cat([y, y.flip(2) * y.new_tensor([1, -1, 1])], 1)
    return y.flatten(0, 1).contiguous()


def shaping(axes, body_q, obj_q, target, force_w, gap, enabled, phase):
    """Only a bounded auxiliary. Missing force never earns supported contact."""
    world = quat_rotate(body_q, axes.expand_as(force_w))
    current = group_directions(
        quat_rotate_inverse(obj_q[:, None].expand_as(body_q), world)
    )
    agreement = (current * target).sum(-1).clamp(-1, 1)
    # Fingers and thumb can oppose each other, so don't average their normals.
    orient = (0.75 * agreement[..., 0] + 0.25 * agreement[..., 1] + 1.0) * 0.5
    near = torch.exp(-gap.amin(-1) / 0.16)
    ramp = (1.0 - phase.abs() / 25.0).clamp_min(0)[:, None]
    # Normal force on the finger opposes its flexion on pad contacts.
    # Exclude thumb, lateral force, and contacts away from the requested patch.
    unit = normalize(force_w, dim=-1)
    inward = -(unit * world).sum(-1).reshape(-1, 2, 6)
    # Compare the same measured reaction with the requested flexion direction.
    # A support underneath the table may legitimately use the extensor side.
    obj_force = quat_rotate_inverse(obj_q[:, None].expand_as(body_q), unit).reshape(
        -1, 2, 6, 3
    )
    expected = -(obj_force[..., 2:, :] * target[:, :, :1]).sum(-1)
    force = force_w.norm(dim=-1).reshape_as(gap)
    use = ((force > 1.0) & (gap <= 0.08))[..., 2:]
    facing = inward[..., 2:]
    side = facing.sign() * ((facing.abs() - 0.35) / 0.65).clamp(0, 1)
    direction = expected.sign() * ((expected.abs() - 0.35) / 0.65).clamp(0, 1)
    # Bounded agreement, no incentive for larger impulses. Ambiguous stays neutral.
    proxy = (side * direction * use).sum(2) / use.sum(2).clamp_min(1)
    window = ((phase >= -10) & (phase <= 20))[:, None]
    extra = 0.65 * ramp * near * orient + 0.85 * window * proxy
    return (extra * enabled).sum(-1) / enabled.sum(-1).clamp_min(1)
