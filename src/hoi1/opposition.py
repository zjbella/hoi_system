"""Match reference thumb opposition without prescribing a preferred side or height.

Nearest signed surface normals of five boxes are an approximation of the small
table mesh. The score transfers to any decomposed mesh with a matching AABB
prior. These computations do not affect physics or the observation.
"""

import torch
import torch.nn.functional as F


def surface(p, boxes):
    lo, hi = boxes[:, 0], boxes[:, 1]
    mid, half = (lo + hi) * 0.5, (hi - lo) * 0.5
    x = p.unsqueeze(-2) - mid
    v = x.abs() - half
    outer = torch.relu(v)
    face, idx = v.max(-1)
    sd = outer.norm(dim=-1) + face.clamp_max(0)
    pick = sd.argmin(-1)
    index = pick[..., None, None].expand(*pick.shape, 1, 3)

    def chosen(a):
        return a.gather(-2, index).squeeze(-2)

    dv = chosen(outer)
    # Interior points use the normal of the nearest face, not a flipped
    # point-to-surface vector. A signed distance gate rejects deep penetration.
    axis = idx.gather(-1, pick[..., None])
    basis = torch.zeros_like(dv).scatter_(-1, axis, 1.0)
    normal = torch.where(
        dv.amax(-1, keepdim=True) > 1e-5, F.normalize(dv, dim=-1), basis
    )
    return sd.gather(-1, pick[..., None]).squeeze(-1), normal * chosen(x).sign()


def pair_shape(links, boxes):
    gap, n = surface(links, boxes)
    return ((1 - (n[..., :1, :] * n[..., 1:, :]).sum(-1)) * 0.5).clamp(0, 1), gap


def match(links, target, labels, forces, boxes):
    """Per-hand active demonstrations, 5 landmarks per hand. No z predicate."""
    ref, _ = pair_shape(target, boxes)
    actual, gap = pair_shape(links, boxes)
    near = torch.exp(-(links - target).square().sum(-1) / 0.060**2)
    reach = torch.exp(-gap.abs() / 0.045)
    # A finger far away on the opposite side of the table earns little.
    geom = near * (0.3 + 0.7 * reach)
    closure = (geom[..., :1] * geom[..., 1:]).sqrt()
    desired = 1.0 - (actual - ref).abs()
    # Use actual load, with a gradient for matching the pre-grip configuration.
    contact = (forces / 4.0).clamp(0.0, 1.0)
    loaded = contact.amax(-1, keepdim=True)
    value = closure * (0.2 + 0.8 * desired) * (0.4 + 0.6 * loaded)
    weight = 1 + labels[..., 1:].float()
    hand = (value * weight).sum(-1) / weight.sum(-1)
    active = labels.any(-1)
    return (hand * active).sum(-1) / active.sum(-1).clamp_min(1)


def hand_onsets(labels, lengths):
    """First labelled tick per hand and per demonstration. -1 means never active."""
    assert labels.ndim == 3 and labels.shape[1] == 2
    start = lengths.cumsum(0) - lengths
    host = torch.arange(len(lengths), device=labels.device).repeat_interleave(
        lengths, output_size=len(labels)
    )
    t = torch.arange(len(labels), device=labels.device) - start[host]
    first = torch.full(
        (len(lengths), 2), len(labels), device=labels.device, dtype=t.dtype
    )
    first.scatter_reduce_(
        0,
        host[:, None].expand(-1, 2),
        torch.where(labels.any(-1), t[:, None], len(labels)),
        reduce="amin",
    )
    return first.masked_fill(first == len(labels), -1)


def arrival(actual, reference, onsets, step):
    """Dense object-relative landmark precision in a short, reference-timed pulse.

    The first label of each hand can precede the selected cue by over a second.
    Broad and narrow kernels reward both approaching and aligning a hand before load.
    Hands without a reference contact contribute nothing, even at reset time.
    """
    lag = step[:, None] - onsets
    gate = torch.minimum((lag + 40) / 20.0, (15 - lag) / 10.0).clamp(0, 1) * (
        onsets >= 0
    )
    d2 = (actual - reference).square().sum(-1)
    precision = 0.4 / (1 + d2 / 0.10**2) + 0.6 / (1 + d2 / 0.03**2)
    return (gate * precision.mean(-1)).sum(-1) / gate.sum(-1).clamp_min(1)


class ContactPulse:
    """One short, force-gated closure bonus per reference contact bout per hand.

    Losing contact never pauses or replenishes the window. A new episode or
    a sustained release in the reference re-arms it. Rows reset independently.
    """

    def __init__(self, n, device, duration, release):
        if duration < 1 or release < 1:
            raise ValueError("Contact pulse and release must be positive frame counts")
        self.duration = duration
        self.release = release
        self.first = torch.full((n, 2), -1, dtype=torch.long, device=device)
        self.last_reference = self.first.clone()

    def reset(self, ids):
        self.first[ids] = -1
        self.last_reference[ids] = -1

    def gate(self, active, opposed_contact, frame):
        now = frame.reshape(-1, 1).long()
        # Count consecutive reference-off frames, not the actor's open fingers.
        released = (now - self.last_reference - active.long()) >= self.release
        self.first.masked_fill_(released, -1)
        self.last_reference.copy_(torch.where(active, now, self.last_reference))
        start = active & opposed_contact & (self.first < 0)
        self.first.copy_(torch.where(start, now, self.first))
        age = now - self.first
        return (
            active
            & opposed_contact
            & (self.first >= 0)
            & (age >= 0)
            & (age < self.duration)
        )


def loaded_surface(
    target, labels, forces, patch, boxes, *, audit=False, pulse=None, frame=None
):
    """Score table-filtered patches only. Object frame, N x 2 x 6 x 3.

    Weave supplies link origins, not measured contact points. The closest face
    to each marked link is an estimate. Thumb opposition is required only on
    frames where the reference actually spans two different faces.
    """
    finite = torch.isfinite(patch).all(-1)
    patch = torch.where(finite[..., None], patch, 0.0)
    gap, normal = surface(patch, boxes)
    _, expected = surface(target, boxes)
    error = (target - patch).norm(dim=-1)
    agreement = (expected * normal).sum(-1)
    valid = (
        finite
        & labels
        & torch.isfinite(forces)
        & (forces > 1.0)
        & (gap.abs() <= 0.012)
        & (error <= 0.08)
        & (agreement > 0.25)
    )
    qualified = (
        valid.float()
        * (torch.nan_to_num(forces) / 3.0).clamp(0, 1)
        * torch.exp(-error.square() / 0.055**2)
    )

    def opposed(n):
        return (n[..., :2, None, :] * n[..., None, 2:, :]).sum(-1) < -0.3

    want = opposed(expected) & labels[..., :2, None] & labels[..., None, 2:]
    pair = torch.minimum(qualified[..., :2, None], qualified[..., None, 2:])
    closure = (pair * want * opposed(normal)).amax((-1, -2))
    if pulse is not None:
        if frame is None:
            raise ValueError("A per-environment frame clock is required")
        gate = pulse.gate(labels.any(-1), closure > 0, frame)
        closure = closure * gate
    coverage = qualified.sum(-1) / labels.sum(-1).clamp_min(1)
    # Individual loaded links give partial credit. No force, no contact credit.
    score = torch.where(want.any((-1, -2)), 0.35 * coverage + 0.65 * closure, coverage)
    value = score.sum(-1) / labels.any(-1).sum(-1).clamp_min(1)
    if audit:
        return value, valid, want.any((-1, -2)), closure > 0
    return value
