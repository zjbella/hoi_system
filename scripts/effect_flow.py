"""Conditional flow matching on SHORT PHYSICAL RESPONSES.

The pretraining prior remains independently reproducible. Compare the executed
pose at the confirmed request with the REQUEST that elicited the behavior. The latter avoids
substituting the policy's tracking bias for a command. The auxiliary target always
comes from the simulator. Only training families contribute any flow targets.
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
    return Rotation.from_euler("z", k[:, None] * np.pi / 2).as_matrix().astype("f")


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


def conditioning(p, condition="full"):
    t = p["task"]
    if condition == "no_goal":
        t = t.copy()
        t[:, -9:] = np.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        p = {**p, "task": t}
    elif condition == "no_mass":
        p = {**p, "mass_ratio": np.ones(len(t), "f")}
    elif condition != "full":
        raise ValueError(condition)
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


GEOM_DIM = 1024 + 3


def object_features(p, ix=None):
    """Mesh-frame unit PointNet++ descriptor and XYZ extents in metres.

    Historical physics pools contain only smalltable and predate object_name.
    Resolve after indexing, not before, so a filtered minibatch keeps its own mesh.
    """
    n = len(p["task"])
    if ix is None:
        ix = np.arange(n)
    if "object_geom" in p:
        raw = np.asarray(p["object_geom"], dtype=np.float32)
        rows = (
            np.broadcast_to(raw, (n, GEOM_DIM))[ix]
            if raw.shape in ((GEOM_DIM,), (1, GEOM_DIM), (n, GEOM_DIM))
            else None
        )
        if rows is None:
            raise ValueError("object_geom must be [1027] or [batch,1027]")
    else:
        from genrl.data.geometry import object_shape_table

        names = np.broadcast_to(
            np.asarray(p.get("object_name", "smalltable")).astype(str), (n,)
        )[ix]
        if not len(names):
            return np.empty((0, GEOM_DIM), dtype="f")
        keys, inverse = np.unique(names, return_inverse=True)
        if any(not k or not k.replace("_", "").isalnum() for k in keys):
            raise ValueError("Expected object mesh identifiers")
        rows = object_shape_table(
            Path(__file__).resolve().parents[1] / "data", keys
        ).numpy()[inverse]
    norms = np.linalg.norm(rows[:, :1024], axis=1)
    if (
        not np.isfinite(rows).all()
        or np.any(rows[:, -3:] <= 0)
        or not np.allclose(norms, 1, atol=1e-3)
    ):
        raise ValueError(
            "Need finite unit PointNet++ vectors and positive XYZ extents (m)"
        )
    return rows


def model_context(p, ck):
    """Use the same conditioning path during preference tuning and inference."""
    a, j = map(torch.from_numpy, conditioning(p, ck.get("condition", "full")))
    ctx = torch.cat([a, (((j - ck["bm"]) / ck["bs"]) @ ck["P"]) / ck["ps"]], 1)
    c = ((ctx - ck["mu"]) / ck["sd"]).clamp(-4, 4)
    if ck.get("geom_dim", 0):
        if ck["geom_dim"] != GEOM_DIM:
            raise ValueError("Unsupported geometry format")
        return torch.cat([c, torch.from_numpy(object_features(p))], 1)
    if "object_geom" in p or np.any(
        np.asarray(p.get("object_name", "smalltable")) != "smalltable"
    ):
        raise ValueError(
            "This legacy checkpoint has no geometry branch. Refit the flow."
        )
    return c


def feedback(p, y, m, condition="full"):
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
        {key: p[key][ix] for key in ("task", "clock", "mass_ratio") if key in p},
        condition,
    )
    return x, extra, a, b, weight.astype("f"), p["host"][ix], object_features(p, ix)


def accepted_requests(p, y, motion, condition="full", source="request"):
    """Advantage-weighted flow on proposed clips with *measured* effect targets.

    Jointly predict a 300 ms translation, SO(3) log, sustained minimum clearance
    and loaded time. The last 3 pose knots remain a motion-prior proposal. They
    are never treated as measured consequences of executing the command.
    """
    audit(p, y)
    eligible = (p["split"] == 0) & y["valid_15"] & ~y["fall"]
    if "donor" in p:
        eligible &= p["lane"] >= 2
    eligible &= (p["miss"] <= 0.060) & (p["penetration"] <= 0.035)
    eligible &= y["joint"] | y["partial"] | y.get("supported_lift", y["height_only"])
    if "lost_lift" in y:
        eligible &= ~y["lost_lift"]
    ix = np.flatnonzero(eligible)
    assert (p["host"][ix] // 5 % 5 > 1).all()
    b = quarter(p["task"][ix])
    x = transform(p["clip"][ix], b)
    measured = y["effect_15"][ix]
    extra = columns(
        rotate_vectors(measured[:, :6], b),
        y["requested_held_lift"][ix],
        np.minimum(y["loaded_seconds"][ix], 3.0),
    )
    if source in ("realized", "mixture"):
        # Same accepted rows and importance weights for the measured-control
        # experiment. Only replace the trajectory, never the outcome or context.
        if motion is None or "event_tick" not in motion:
            raise ValueError(
                "Collect synchronized physical motion before comparing clip sources"
            )
        rows = motion["rows"]
        assert (p["split"][rows] == 0).all()
        loc = np.searchsorted(rows, ix)
        assert np.array_equal(rows[loc], ix) and motion["motion_valid"][loc].all()
        np.testing.assert_array_equal(motion["event_tick"][loc], y["contact_time"][ix])
        actual = transform(motion_features(motion["motion"][loc]), b)
        # The .3 s part of supervision must equal the measured end knot.
        np.testing.assert_allclose(actual[:, 12, 62:65], extra[:, :3], atol=2e-4)
        rel = rot6(actual[:, 12, 65:71])
        err = Rotation.from_matrix(rel).inv() * Rotation.from_rotvec(extra[:, 3:6])
        assert (err.magnitude() < 0.002).all()
        if source == "realized":
            x = actual
    z = (
        utility(event_matrix(y))[ix]
        + 0.55 * y["first_region"][ix]
        + 0.15 * y["height_only"][ix]
    )
    w = np.exp(np.clip(1.65 * (z - 2.0), -5.0, 3.0))
    group = ix // (1 + int(p["lane"].max()))
    w = w / np.bincount(group, weights=w)[group].clip(0.05)
    a, j = conditioning(
        {k: p[k][ix] for k in ("task", "mass_ratio", "clock") if k in p}, condition
    )
    assert np.isfinite(x).all() and (w > 0).all()
    values = (x, extra, a, j, w.astype("f"), p["host"][ix], object_features(p, ix))
    if source == "mixture":
        # Entire trajectories, never interpolate two different grasps.
        return (
            np.concatenate([x, actual]),
            *(np.concatenate([v, v]) for v in values[1:]),
        )
    return values


def norm(x, floor):
    return x.mean(0), x.std(0).clamp_min(floor)


def basis(x, dim):
    # Thin deterministic PCA with the covariance of the training rows.
    eig, U = torch.linalg.eigh((x.T @ x) / (len(x) - 1))
    return U[:, -dim:].flip(1).contiguous(), eig[-dim:].flip(0).clamp_min(0.003).sqrt()


class Flow(nn.Module):
    def __init__(self, dim, condition, geom_dim=0):
        super().__init__()
        self.geom_dim = geom_dim
        if geom_dim:
            # Mesh vectors have unit L2 norm. Keep metric size separate from shape.
            # Never z-score either one over a single-object dataset.
            self.shape = nn.Sequential(nn.Linear(1024, 32), nn.SiLU())
            condition += 32 + 3
        self.net = nn.Sequential(
            nn.Linear(dim + condition + 3, 192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Linear(192, dim),
        )

    def forward(self, x, t, c):
        if self.geom_dim:
            c = torch.cat(
                [
                    c[:, : -self.geom_dim],
                    self.shape(32 * c[:, -self.geom_dim : -3]),
                    c[:, -3:],
                ],
                1,
            )
        return self.net(
            torch.cat((x, t, (t * torch.pi).sin(), (t * torch.pi).cos(), c), 1)
        )


def fit(
    pairs, steps=1400, seed=53, target="executed", condition="full", effect_loss=0.4
):
    torch.manual_seed(seed)
    actors = {str(y["checkpoint"]) for _, y, _ in pairs}
    profiles = {str(y["physics"]) for _, y, _ in pairs}
    assert len(actors) == len(profiles) == 1
    if target == "executed":
        records = [feedback(p, y, m, condition) for p, y, m in pairs]
    elif target in ("request", "realized", "mixture"):
        records = [accepted_requests(p, y, m, condition, target) for p, y, m in pairs]
    else:
        raise ValueError(target)
    x, extra, a, b, w, h, geom = [
        torch.from_numpy(np.concatenate(t)) for t in zip(*records)
    ]
    if len(x) < 32:
        raise ValueError("Insufficient physically executed training clips")
    m, s = norm(x, 0.035)
    xm = ((x - m) / s).flatten(1)
    B, scale = basis(xm, min(36, len(x) // 2))
    code = (xm @ B) / scale
    if effect_loss < 0:
        raise ValueError("The effect loss must be nonnegative")
    if effect_loss == 0:
        # Omit measured effects from both the input to the flow and the loss.
        extra = torch.zeros_like(extra)
    em, es = norm(extra, 0.03)
    bm, bs = norm(b, 0.10)
    P, ps = basis((b - bm) / bs, 8)
    context = torch.cat([a, ((b - bm) / bs @ P) / ps], 1)
    mu, sd = norm(context, 0.04)
    c = ((context - mu) / sd).clamp(-4, 4)
    u = torch.cat((code, (extra - em) / es), 1).clamp(-5, 5)
    f = Flow(u.size(1), c.size(1), GEOM_DIM)
    opt = torch.optim.AdamW(f.parameters(), lr=0.001, weight_decay=0.002)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    for step in range(steps):
        row = torch.multinomial(w, 192, replacement=True)
        x1 = u[row]
        x0 = torch.randn_like(x1)
        t = torch.rand(len(x1), 1)
        noisy = c[row] + 0.035 * torch.randn_like(c[row])
        if effect_loss == 0:
            x0[:, -8:] = 0
        pred = f(torch.lerp(x0, x1, t), t, torch.cat([noisy, geom[row]], 1))
        error = (pred - (x1 - x0)).square()
        loss = error[:, :-8].mean() + effect_loss * error[:, -8:].mean()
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
        "geom_dim": GEOM_DIM,
        "geom_encoder": "pointnet2.modelnet40.openpoints",
        "geom_unique": len(torch.unique(geom, dim=0)),
        "size_units": "metres",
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
        "target": target,
        "condition": condition,
        "effect_loss": effect_loss,
        "steps": steps,
    }


@torch.no_grad()
def sample(
    task,
    mass_ratio,
    clock,
    ck,
    k=8,
    seed=233,
    steps=32,
    noise_group=None,
    *,
    object_name="smalltable",
    object_geom=None,
    intent=None,
    fixed_clip=None,
    full_response=False,
):
    """Sample without access to held demonstrations. CPU reproducible Heun integration."""
    p = dict(task=task, mass_ratio=mass_ratio, clock=clock, object_name=object_name)
    if object_geom is not None:
        p["object_geom"] = object_geom
    if ck.get("intent_version") == 1:
        from intent_flow import sample as sample_intent

        x, post = sample_intent(p, ck, k, seed, steps, noise_group, intent, fixed_clip)
        return x, post if full_response else post[:, :8]
    if intent is not None or fixed_clip is not None:
        raise ValueError(
            "Requested intent or fixed clip requires the intent checkpoint"
        )
    c = model_context(p, ck).repeat_interleave(k, 0)
    f = Flow(len(ck["scale"]) + 8, len(ck["mu"]), ck.get("geom_dim", 0))
    f.load_state_dict(ck["state"])
    f.eval()
    u = torch.randn(
        len(c), len(ck["scale"]) + 8, generator=torch.Generator().manual_seed(seed)
    )
    if noise_group is not None:
        _, group = np.unique(noise_group, return_inverse=True)
        assert len(group) == len(task)
        u = u.reshape(len(task), k, -1)[torch.as_tensor(group)].flatten(0, 1)
    predict_post = ck.get("effect_loss", 0.4) > 0
    if not predict_post:
        u[:, -8:] = 0
    for i in range(steps):
        t = u.new_full((len(u), 1), i / steps)
        v = f(u, t, c)
        if not predict_post:
            v[:, -8:] = 0
        u = u + (v + f(u + v / steps, t + 1 / steps, c)) / (2 * steps)
        if not predict_post:
            u[:, -8:] = 0
    z = u[:, :-8].clamp(-4, 4)
    x = ck["m"] + ck["s"] * ((z * ck["scale"]) @ ck["B"].T).reshape(-1, *ck["m"].shape)
    target = (u[:, -8:] * ck["es"] + ck["em"]).numpy()
    b = np.repeat(quarter(task), k, axis=0).transpose(0, 2, 1)
    target[:, :6] = rotate_vectors(target[:, :6], b)
    target[:, 6:] = np.maximum(0, target[:, 6:])
    return transform(x.numpy(), b), target


def rotate_vectors(x, b):
    return (x.reshape(len(b), -1, 3) @ b).reshape(x.shape)


def load_groups(dirs, actor, target="executed"):
    pairs = []
    for d in dirs:
        assert not (d / (actor + "_physics_errors.log")).stat().st_size
        pairs.append(
            (
                read(d / "pool.npz"),
                read(d / (actor + ".npz")),
                read(d / (actor + ".motions.npz"))
                if target in ("executed", "realized", "mixture")
                else None,
            )
        )
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("dirs", nargs="+", type=Path)
    parser.add_argument("--actor", default="wrist")
    parser.add_argument("--steps", type=int, default=1400)
    parser.add_argument("--target", choices=("executed", "request"), default="executed")
    parser.add_argument(
        "--condition", choices=("full", "no_goal", "no_mass"), default="full"
    )
    parser.add_argument("--effect-loss", type=float, default=0.4)
    args = parser.parse_args()
    torch.set_num_threads(3)
    ck = fit(
        load_groups(args.dirs, args.actor, args.target),
        args.steps,
        target=args.target,
        condition=args.condition,
        effect_loss=args.effect_loss,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(ck, args.out / "response_flow.pt")
    report = {key: v for key, v in ck.items() if isinstance(v, (str, int, float))}
    print(report)
    (args.out / "flow_summary.json").write_text(json.dumps(report, indent=2))
