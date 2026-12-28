"""Conditional flow over a proposed contact and its 0.3/0.6/1.0 s effects.
Input intent is 0.6 s displacement, rotation log and sustained clearance.
Translation and rotation axes are the initial object frame. Units m, rad, m.
"""

import numpy as np
import torch
from effect_flow import Flow, matrix, model_context, quarter, rotate_vectors, transform
from outcomes import rot6
from scipy.spatial.transform import Rotation
from torch import nn

SCALE = np.array([0.25, 0.25, 0.25, 0.55, 0.55, 0.55, 0.3], "f")


def intent_for(task, command=None):
    """Optional [N,7] caller override. Default plans part of the terminal motion."""
    if command is not None:
        cmd = np.asarray(command, "f")
        if (
            cmd.shape != (len(task), 7)
            or not np.isfinite(cmd).all()
            or (cmd[:, 6] < 0).any()
        ):
            raise ValueError("intent must be finite [B,7] with nonnegative clearance")
        return cmd
    delta = task[:, -9:-6]
    rv = Rotation.from_matrix(rot6(task[:, -6:])).as_rotvec()
    return np.column_stack(
        [
            delta * np.array([0.55, 0.55, 0.82]),
            0.45 * rv,
            np.maximum(delta[:, 2], 0) * 0.9,
        ]
    ).astype("f")


def encode(cmd, b):
    a = cmd.copy()
    a[:, :6] = rotate_vectors(cmd[:, :6], b)
    return torch.from_numpy((a / SCALE).clip(-4, 4))


def context(base, h, fixed):
    # Keep the PointNet++ branch at the end of the original vector.
    return torch.cat([base[:, :-1027], h, fixed, base[:, -1027:]], 1)


def init(ck):
    """Expand parent exactly at initialization. Extra columns start at zero."""
    w = len(ck["scale"]) + 8
    n = len(ck["mu"])
    if ck.get("geom_dim") != 1027 or ck.get("intent_version"):
        raise ValueError("Expected a geometry parent")
    parent = Flow(w, n, 1027)
    parent.load_state_dict(ck["state"])
    f = Flow(w + 12, n + 8, 1027)
    f.shape.load_state_dict(parent.shape.state_dict())
    with torch.no_grad():
        first = f.net[0]
        a = parent.net[0]
        first.weight.zero_()
        first.bias.copy_(a.bias)
        first.weight[:, :w] = a.weight[:, :w]
        first.weight[:, w + 12 : w + 15 + n] = a.weight[:, w : w + 3 + n]
        first.weight[:, -35:] = a.weight[:, -35:]
        f.net[2].load_state_dict(parent.net[2].state_dict())
        f.net[-1].weight.zero_()
        f.net[-1].bias.zero_()
        f.net[-1].weight[:w] = parent.net[-1].weight
        f.net[-1].bias[:w] = parent.net[-1].bias
    return f, parent.requires_grad_(False).eval()


def code(x, ck):
    x = torch.as_tensor(x, dtype=torch.float32)
    return (((x - ck["m"]) / ck["s"]).flatten(1) @ ck["B"]) / ck["scale"]


def examples(p, y, trace, ck):
    # Direction in effect_15 etc is relative to the object at first confirmed contact.
    good = (
        y["contact"]
        & y["valid_15"]
        & ~y["fall"]
        & ~y["dropped"]
        & ~y["tipped"]
        & ~y["lost_lift"]
    )
    good &= (
        (p["miss"] <= 0.06)
        & (p["penetration"] <= 0.035)
        & (y["precontact_motion"] <= 0.05)
    )
    good &= y["loaded_seconds"] >= 0.16
    ix = np.flatnonzero(good)
    if not len(ix):
        raise ValueError("No eligible contacts")
    t = p["task"][ix]
    b = quarter(t)
    u, mask, mid = physical_targets(p, y, trace, ix, b)
    loaded = u[:, 6]
    observed = np.column_stack([mid, loaded]).astype("f")
    planned = intent_for(t)
    observed[~y["valid_30"][ix]] = planned[~y["valid_30"][ix]]
    # Smooth credit for partial progress, orientation and load. A weak transport
    # can teach its effects without getting full imitation weight.
    prog = (1 - y["min_m"][ix] / np.maximum(y["initial_m"][ix], 0.15)).clip(0, 1)
    rot = np.exp(-np.square(y["angle_at_closest"][ix] / 0.5))
    lift = np.where(
        y["lift_task"][ix],
        np.minimum(loaded / np.maximum(y["goal_clearance"][ix], 0.1), 1),
        prog,
    )
    quality = (
        0.12
        + 0.24 * prog
        + 0.14 * rot
        + 0.2 * lift
        + 0.2 * y["settled_joint"][ix]
        + 0.1 * y["aligned_stable"][ix]
    ) * (0.4 + 0.6 * y["first_region"][ix])
    counts = np.bincount(p["case"][ix])
    weights = (quality / np.maximum(1, counts[p["case"][ix]])).astype("f")
    return (
        code(transform(p["clip"][ix], b), ck),
        model_context(p, ck)[ix],
        encode(observed, b),
        encode(planned, b),
        torch.Tensor(u),
        torch.from_numpy(mask),
        torch.Tensor(weights),
        torch.Tensor(quality),
        torch.from_numpy(y["joint"][ix]),
    )


def physical_targets(p, y, trace, ix, b):
    """Observed outcomes, expressed along the supplied initial-object axes."""
    assert y["valid_15"][ix].all()
    with np.load(trace) as tape:
        np.testing.assert_array_equal(tape["rows"], np.arange(len(p["host"])))
        np.testing.assert_array_equal(tape["length"], y["length"])
        np.testing.assert_allclose(tape["goal"][:, :3], p["goal"], atol=1e-4)
        quat = tape["state"][y["contact_time"][ix], ix, 63:67]
    t = p["task"][ix]
    rotation = matrix(quat).transpose(0, 2, 1) @ rot6(t[:, 133:139])

    def physical(h):
        return rotate_vectors(y[f"effect_{h}"][ix, :6], rotation)

    short, mid, long = map(physical, [15, 30, 50])
    loaded = y["requested_held_lift"][ix]
    u = np.column_stack(
        [
            rotate_vectors(short, b),
            loaded,
            np.minimum(y["loaded_seconds"][ix], 3),
            rotate_vectors(mid, b),
            rotate_vectors(long, b),
        ]
    )
    mask = np.column_stack(
        [
            np.ones((len(ix), 8), bool),
            np.repeat(y["valid_30"][ix, None], 6, 1),
            np.repeat(y["valid_50"][ix, None], 6, 1),
        ]
    )
    return u, mask, mid


def fit(ck, groups, steps=800):
    torch.manual_seed(2881)
    f, parent = init(ck)
    records = [examples(p, y, path, ck) for p, y, path in groups]
    z, c, observed, planned, e, mask, w, quality, success = [
        torch.cat(a) for a in zip(*records)
    ]
    # Reuse the first 8 normalization constants for checkpoint compatibility.
    mean = torch.cat([ck["em"], torch.zeros(12)])
    scale = torch.cat([ck["es"], torch.Tensor(np.tile(SCALE[:6], 2))])
    target = torch.cat([z, torch.where(mask, (e - mean) / scale, 0.0)], 1).clamp(-5, 5)
    dim = z.size(1)
    opt = torch.optim.AdamW(f.parameters(), lr=0.00032, weight_decay=0.002)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00002)
    history = []
    for step in range(steps):
        i = torch.multinomial(w, 128, replacement=True)
        x = target[i]
        noise = torch.randn_like(x)
        t = torch.rand(len(i), 1)
        fixed = torch.rand_like(t) < 0.25
        # Inpainting path: the same proposal is known, only future effects are missing.
        noise[:, :dim] = torch.where(fixed, x[:, :dim], noise[:, :dim])
        cond = torch.where(torch.rand_like(t) < 0.65, observed[i], planned[i])
        cond = cond + 0.06 * torch.randn_like(cond)
        noisy = torch.lerp(noise, x, t)
        pred = f(noisy, t, context(c[i], cond, fixed.float()))
        err = (pred - (x - noise)).square()
        imitation = (err[:, :dim].mean(1) * quality[i] * (~fixed[:, 0])).mean()
        response = (err[:, dim:] * mask[i]).sum() / mask[i].sum().clamp_min(1)
        reference = parent(noisy[:, : dim + 8], t, c[i])
        retention = (
            (pred[:, :dim] - reference[:, :dim]).square().mean(1) * (~fixed[:, 0])
        ).mean()
        loss = imitation + 0.85 * response + 2.0 * retention
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(f.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if step % 200 == 0 or step + 1 == steps:
            history.append([step, imitation.item(), response.item(), retention.item()])
    return dict(
        ck,
        state=f.state_dict(),
        intent_version=1,
        forecast_mean=mean,
        forecast_scale=scale,
        intent_training=dict(
            steps=steps,
            rows=len(w),
            partial=int((~success).sum()),
            valid_by_horizon=mask[:, [0, 8, 14]].sum(0).tolist(),
            history=history,
        ),
    )


@torch.no_grad()
def sample(p, ck, k, seed, steps, noise_group, intent=None, fixed_clip=None):
    t = p["task"]
    b = quarter(t)
    n = len(t)
    dim = len(ck["scale"])
    f = Flow(dim + 20, len(ck["mu"]) + 8, 1027)
    f.load_state_dict(ck["state"])
    f.eval()
    locked = fixed_clip is not None
    if locked:
        fixed_clip = np.asarray(fixed_clip, "f")
        if fixed_clip.shape != (n, 13, 71) or not np.isfinite(fixed_clip).all():
            raise ValueError("Expected [N,13,71] finite proposal")
    ctx = context(
        model_context(p, ck),
        encode(intent_for(t, intent), b),
        torch.full((n, 1), float(locked)),
    ).repeat_interleave(k, 0)
    rng = torch.Generator().manual_seed(seed)
    # Match the first 44 Gaussian draws per row with the original model.
    u = torch.cat(
        (
            torch.randn(n * k, dim + 8, generator=rng),
            torch.randn(n * k, 12, generator=rng),
        ),
        1,
    )
    if noise_group is not None:
        _, idx = np.unique(noise_group, return_inverse=True)
        if len(idx) != n:
            raise ValueError("Mismatched noise groups")
        u = u.view(n, k, -1)[idx].flatten(0, 1)
    if locked:
        u[:, :dim] = (
            code(transform(fixed_clip, b), ck).clamp(-5, 5).repeat_interleave(k, 0)
        )
    for j in range(steps):
        time = u.new_full((len(u), 1), j / steps)
        v = f(u, time, ctx)
        if locked:
            v[:, :dim] = 0
        next_v = f(u + v / steps, time + 1 / steps, ctx)
        if locked:
            next_v[:, :dim] = 0
        u += (v + next_v) / (2 * steps)
    inv = np.repeat(b, k, axis=0).transpose(0, 2, 1)
    x = ck["m"] + ck["s"] * (
        (u[:, :dim].clamp(-4, 4) * ck["scale"]) @ ck["B"].T
    ).reshape(-1, *ck["m"].shape)
    clip = np.repeat(fixed_clip, k, axis=0) if locked else transform(x.numpy(), inv)
    out = (u[:, dim:] * ck["forecast_scale"] + ck["forecast_mean"]).numpy()
    out[:, 6:8] = np.maximum(0, out[:, 6:8])
    out[:, 7] = np.minimum(3, out[:, 7])
    for start in [0, 8, 14]:
        out[:, start : start + 6] = rotate_vectors(out[:, start : start + 6], inv)
    return clip, out
