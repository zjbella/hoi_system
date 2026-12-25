"""Conditional flow matching on SHORT PHYSICAL RESPONSES.

The pretraining prior remains independently reproducible. This second flow is
fit to training-family clips actually executed in Isaac, anchored at first
bilateral force. It jointly generates full-body poses and post-contact effects.
No reference clip, index or simulator is used in the sampling function.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from outcomes import (
    audit,
    axes,
    columns,
    context_features,
    event_matrix,
    read,
    rot6,
    utility,
)
from scipy.spatial.transform import Rotation
from torch import nn


def quarter(task):
    """Choose the nearest quarter turn. Return the canonical axes in object coordinates."""
    b = axes(task)
    k = np.rint(np.arctan2(b[:, 1, 0], b[:, 0, 0]) / (np.pi / 2))
    return Rotation.from_euler("z", k * np.pi / 2).as_matrix().astype("f")


def matrix(q):
    return (
        Rotation.from_quat(q.reshape(-1, 4)[:, [1, 2, 3, 0]])
        .as_matrix()
        .reshape(*q.shape[:-1], 3, 3)
        .astype("f")
    )


def six(m):
    return m[..., :2].swapaxes(-1, -2).reshape(*m.shape[:-2], 6)


def transform(x, b):
    """Rigid change of object axes, with conjugation for object motion."""
    a = b.transpose(0, 2, 1)[:, None]
    y = x.copy()
    y[:, :, 53:56] = x[:, :, 53:56] @ b
    y[:, :, 56:62] = six(a @ rot6(x[:, :, 56:62]))
    y[:, :, 62:65] = x[:, :, 62:65] @ b
    y[:, :, 65:71] = six(a @ rot6(x[:, :, 65:71]) @ b[:, None])
    return y


def motion_features(state):
    """Object coordinates until contact. Use the contact frame for every future pose."""
    table = state[:, :, 60:63]
    q = matrix(state[:, :, 63:67])
    base = table.copy()
    base[:, 10:] = table[:, 9:10]
    Q = q.copy()
    Q[:, 10:] = q[:, 9:10]

    def local(x):
        return np.einsum("bti,btij->btj", x - base, Q)

    qt = Q.swapaxes(-1, -2)
    return np.concatenate(
        (
            state[:, :, 7:60],
            local(state[:, :, :3]),
            six(qt @ matrix(state[:, :, 3:7])),
            local(table),
            six(qt @ q),
        ),
        axis=-1,
    ).astype("f")


def conditioning(p):
    t = p["task"]
    b = quarter(t)
    # Canonical orientation residual and velocities in the same object coordinates.
    base = t[:, 53:56]
    unit = base / np.linalg.norm(base, axis=-1, keepdims=True).clip(0.001)
    Q = rot6(t[:, 133:139])
    vel = np.concatenate([t[:, 124:130], t[:, 139:145]], -1).reshape(len(t), 4, 3)
    g = t[:, -9:-6]
    g_rotation = b.transpose(0, 2, 1) @ rot6(t[:, -6:]) @ b
    geo = columns(
        context_features(p),
        np.einsum("bi,bij->bj", unit, b),
        np.einsum("bi,bij->bj", g, b),
        six(g_rotation),
        vel @ Q @ b,
    )
    # Posture and joint rates are compressed by an independent start-state PCA.
    return geo, columns(t[:, :53], t[:, 71:124])


def feedback(p, y, m):
    audit(p, y)
    rows = m["rows"]
    assert (p["split"][rows] == 0).all()
    if "donor" in p:
        assert (p["lane"][rows] >= 2).all()
    ix = rows[m["motion_valid"]]
    state = m["motion"][m["motion_valid"]]
    # Strongest examples are on-request grasps. Downweight mild mismatches;
    # never train on falls or motions that did not cause transport.
    good = (
        (~y["fall"][ix])
        & y["contact"][ix]
        & (y["partial"][ix] | y["joint"][ix] | y["height_only"][ix])
    )
    state, ix = state[good], ix[good]
    relative = motion_features(state)
    x = transform(relative, quarter(p["task"][ix]))
    # Outcome includes grounded load capacity: sustained height, duration of dual
    # load, observed 300ms translation and rotation, under a known tested mass.
    delta = x[:, 12, 62:65]
    omega = Rotation.from_matrix(rot6(x[:, 12, 65:71])).as_rotvec()
    extra = columns(
        delta, omega, y["held_lift"][ix], np.minimum(y["loaded_seconds"][ix], 3.0)
    )
    w = utility(event_matrix(y))[ix]
    weight = (0.3 + np.exp(np.clip(w - 0.7, -2, 2))) * (
        0.4 + 0.6 * y["first_region"][ix]
    )
    # Equalize the total weight contributed by each task so easy pushes cannot swamp lifts.
    k = p["lane"].max() + 1
    den = np.bincount(ix // k, weights=weight)
    weight /= den[ix // k].clip(0.01)
    assert np.isfinite(x).all() and (weight > 0).all()
    a, b = conditioning(
        {key: p[key][ix] for key in ("task", "clock", "mass_ratio") if key in p}
    )
    return x, extra, a, b, weight.astype("f"), p["host"][ix]


def norm(x, floor):
    return x.mean(0), x.std(0).clamp_min(floor)


def basis(x, dim):
    # Thin deterministic PCA with the covariance of the training rows.
    eig, U = torch.linalg.eigh((x.T @ x) / (len(x) - 1))
    return U[:, -dim:].flip(1).contiguous(), eig[-dim:].flip(0).clamp_min(0.003).sqrt()


class Flow(nn.Module):
    def __init__(self, dim, condition):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + condition + 3, 192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Linear(192, dim),
        )

    def forward(self, x, t, c):
        return self.net(
            torch.cat((x, t, (t * torch.pi).sin(), (t * torch.pi).cos(), c), 1)
        )


def fit(pairs, steps=1400, seed=53):
    torch.manual_seed(seed)
    actors = {str(y["checkpoint"]) for _, y, _ in pairs}
    profiles = {str(y["physics"]) for _, y, _ in pairs}
    assert len(actors) == len(profiles) == 1
    records = [feedback(p, y, m) for p, y, m in pairs]
    x, extra, a, b, w, h = [torch.from_numpy(np.concatenate(t)) for t in zip(*records)]
    if len(x) < 32:
        raise ValueError("Insufficient physically executed training clips")
    m, s = norm(x, 0.035)
    xm = ((x - m) / s).flatten(1)
    B, scale = basis(xm, min(36, len(x) // 2))
    code = (xm @ B) / scale
    em, es = norm(extra, 0.03)
    bm, bs = norm(b, 0.10)
    P, ps = basis((b - bm) / bs, 8)
    context = torch.cat([a, ((b - bm) / bs @ P) / ps], 1)
    mu, sd = norm(context, 0.04)
    c = ((context - mu) / sd).clamp(-4, 4)
    u = torch.cat((code, (extra - em) / es), 1).clamp(-5, 5)
    f = Flow(u.size(1), c.size(1))
    opt = torch.optim.AdamW(f.parameters(), lr=0.001, weight_decay=0.002)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    for step in range(steps):
        row = torch.multinomial(w, 192, replacement=True)
        x1 = u[row]
        x0 = torch.randn_like(x1)
        t = torch.rand(len(x1), 1)
        noisy = c[row] + 0.035 * torch.randn_like(c[row])
        pred = f(torch.lerp(x0, x1, t), t, noisy)
        error = (pred - (x1 - x0)).square()
        loss = error[:, :-8].mean() + 0.4 * error[:, -8:].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(f.parameters(), 1.0)
        opt.step()
        decay.step()
        if step % 400 == 0:
            print("response flow", step, "loss", round(loss.item(), 4), flush=True)
    # No training corpus in checkpoint, only learned weights, projections and moments.
    return {
        "state": f.state_dict(),
        "m": m,
        "s": s,
        "B": B,
        "scale": scale,
        "em": em,
        "es": es,
        "bm": bm,
        "bs": bs,
        "P": P,
        "ps": ps,
        "mu": mu,
        "sd": sd,
        "actor": actors.pop(),
        "profile": profiles.pop(),
        "count": len(x),
        "seed": seed,
        "training_starts": len(h.unique()),
        "post_dim": 8,
        "steps": steps,
    }


@torch.no_grad()
def sample(task, mass_ratio, clock, ck, k=8, seed=233, steps=32):
    """Sample without access to held demonstrations. CPU reproducible Heun integration."""
    a, b = [
        torch.from_numpy(t)
        for t in conditioning({"task": task, "mass_ratio": mass_ratio, "clock": clock})
    ]
    pose = (b - ck["bm"]) / ck["bs"]
    ctx = torch.cat((a, (pose @ ck["P"]) / ck["ps"]), 1)
    c = ((ctx - ck["mu"]) / ck["sd"]).clamp(-4, 4).repeat_interleave(k, 0)
    f = Flow(len(ck["scale"]) + 8, len(ck["mu"]))
    f.load_state_dict(ck["state"])
    f.eval()
    u = torch.randn(
        len(c), len(ck["scale"]) + 8, generator=torch.Generator().manual_seed(seed)
    )
    for i in range(steps):
        t = u.new_full((len(u), 1), i / steps)
        v = f(u, t, c)
        u = u + (v + f(u + v / steps, t + 1 / steps, c)) / (2 * steps)
    z = u[:, :-8].clamp(-4, 4)
    x = ck["m"] + ck["s"] * ((z * ck["scale"]) @ ck["B"].T).reshape(-1, *ck["m"].shape)
    target = (u[:, -8:] * ck["es"] + ck["em"]).numpy()
    b = np.repeat(quarter(task), k, axis=0).transpose(0, 2, 1)
    target[:, :6] = rotate_vectors(target[:, :6], b)
    target[:, 6:] = np.maximum(0, target[:, 6:])
    return transform(x.numpy(), b), target


def rotate_vectors(x, b):
    return (x.reshape(len(b), -1, 3) @ b).reshape(x.shape)


def load_groups(dirs, actor):
    pairs = []
    for d in dirs:
        assert not (d / (actor + "_physics_errors.log")).stat().st_size
        pairs.append(
            (
                read(d / "pool.npz"),
                read(d / (actor + ".npz")),
                read(d / (actor + ".motions.npz")),
            )
        )
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("dirs", nargs="+", type=Path)
    parser.add_argument("--actor", default="wrist")
    parser.add_argument("--steps", type=int, default=1400)
    args = parser.parse_args()
    torch.set_num_threads(3)
    ck = fit(load_groups(args.dirs, args.actor), args.steps)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(ck, args.out / "response_flow.pt")
    report = {key: v for key, v in ck.items() if isinstance(v, (str, int))}
    print(report)
    (args.out / "flow_summary.json").write_text(json.dumps(report, indent=2))
