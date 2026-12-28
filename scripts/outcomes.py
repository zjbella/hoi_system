"""Actor-specific physical outcome model and energy-based proposal distribution.

Inputs are observable at proposal time. No demonstration IDs, outcomes or future
motion frames enter inference. Context groups stay together for ranking and
all variants of a source demonstration stay in a single split.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn
from torch.nn import functional as F

EVENTS = (
    "contact",
    "aligned",
    "joint",
    "aligned_joint",
    "stable",
    "faithful_partial",
    "carry",
    "fall",
    "clean_contact",
    "early_both",
)
RELIABILITY = EVENTS + ("first_joint", "end_stable", "retained_lift", "lost_lift")
SUPPORT = RELIABILITY + ("supported_lift", "end_supported", "tipped", "dropped")
# Preserve legacy head names exactly. For new cohorts the same two weights
# score an early grip by its location, not by whether it predated the cue.
SETTLED = SUPPORT[:8] + ("settled_request", "early_other") + SUPPORT[10:]
HORIZONS = (15, 30, 50)
# xyz displacement / rotation vector / minimum vertex clearance / joint load fraction
SCALE = np.array([0.25, 0.25, 0.25, 0.55, 0.55, 0.55, 0.30, 1.0], "f")
D = len(EVENTS)
E = len(SCALE)


def read(path):
    from artifact_paths import artifact_path

    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    for key in ("policy", "checkpoint"):
        value = data.get(key)
        if isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype.kind == "U":
            data[key] = np.asarray(str(artifact_path(str(value))))
    return data


def columns(*xs):
    return np.column_stack([x.reshape(len(x), -1) for x in xs]).astype("f")


def axes(t):
    """Right-handed coordinates: tabletop forward, left, up, in local object coordinates."""
    r = t[:, 53:56]
    front = -r.copy()
    front[:, 2] = 0
    n = np.linalg.norm(front, axis=-1, keepdims=True)
    front = np.where(n < 1e-5, np.array([[1.0, 0, 0]], "f"), front / n.clip(1e-5))
    up = np.zeros_like(front)
    up[:, 2] = 1
    return np.stack((front, np.cross(up, front), up), axis=-1)


def rotate(x, b):
    return (x.reshape(len(b), -1, 3) @ b).reshape(x.shape)


def rot6(x):
    a = x[..., :3]
    b = x[..., 3:]
    return np.stack((a, b, np.cross(a, b)), axis=-1)


def context_features(p, blind=False):
    t = p["task"]
    b = axes(t)
    rg = rot6(t[:, -6:])
    # Conjugating the relative rotation accounts for all four table symmetries.
    rv = Rotation.from_matrix(b.transpose(0, 2, 1) @ rg @ b).as_rotvec().astype("f")
    delta = rotate(t[:, -9:-6], b)
    local = rotate(t[:, 53:62], b)
    z = rot6(t[:, 133:139])[:, 2]
    mass = p.get("mass_ratio", np.ones(len(t), "f"))
    # Translation/yaw of the global simulator origin are intentionally discarded.
    # All initial joints enter the flow. For the much smaller scorer use a normalized
    # posture projection (train-only) alongside these geometric quantities.
    return columns(
        local,
        rotate(z, b),
        t[:, 132],
        p["clock"] / 50.0,
        mass,
        delta * float(not blind),
        rv * float(not blind),
    )


def observations(p, blind=False, dim=33, control=None):
    t = p["task"]
    if control == "nominal":
        # The real measured payload remains in the audit, only the network input changes.
        p = {**p, "mass_ratio": np.ones(len(t), "f")}
    if control == "no_mode":
        return context_features(p, blind)
    b = axes(t)
    c = rotate(p["center"], b)
    off = rotate(p["arm"][:, :, 0] - p["center"], b)
    width = np.linalg.norm(c[:, 0] - c[:, 1], axis=1)
    x = [context_features(p, blind), c, off, width, c.mean(1)]
    if dim == 21:
        x.append(rotate(p["arm"][:, :, 1] - p["center"], b))
    elif dim in (33, 195):
        details = p["detail"].reshape(len(t), 2, 3, 33)
        last = details[:, :, -1]
        f = last[..., 6:24].reshape(len(t), 2, 6, 3)
        opp = f[:, :, :2].mean(2) - f[:, :, 2:].mean(2)
        approach = last[..., :3] - details[:, :, -2, :3]
        x.extend([rotate(last[..., 3:6], b), rotate(opp, b), rotate(approach, b)])
        if dim == 195:
            x.append(rotate(details[..., :24], b))
    elif dim != 15:
        raise ValueError(dim)
    # Pair features have no outcome dependence and are identical across tasks for the same mode.
    return columns(*x)


def physical(y):
    """Return masked, normalized post-touch effects and their validity."""
    e = np.stack([y[f"effect_{d}"][:, :E] for d in HORIZONS], 1)
    m = np.stack([y[f"valid_{d}"] for d in HORIZONS], 1)
    return (e / SCALE).clip(-4, 4).astype("f"), m


def event_matrix(y, labels=None):
    if labels is None:
        if "settled_request" in y and "supported_lift" in y:
            labels = SETTLED
        elif "supported_lift" in y:
            labels = SUPPORT
        else:
            labels = RELIABILITY if "lost_lift" in y else EVENTS
    return columns(*(y[k] for k in labels))


def utility(s):
    # Primary objective and safety/quality tie breakers, fixed before test scoring.
    weights = [0.12, 0.12, 1.0, 0.30, 0.60, 0.45, 0.10, -0.9, 0.18, -0.04]
    if s.shape[-1] == len(RELIABILITY):
        weights.extend([0.3, 0.45, 0.50, -1.20])
    elif s.shape[-1] == len(SUPPORT):
        # The strict and relaxed predicates are correlated. Split the weight.
        weights.extend([0.3, 0.45, 0.25, -0.5, 0.32, 0.48, -0.35, -0.35])
    return s @ np.asarray(weights, dtype="f")


def group_ids(p):
    """No native controls in the proposal set. Cases are contiguous and complete."""
    k = int(p["lane"].max()) + 1
    ids = np.arange(len(p["host"])).reshape(-1, k)
    assert np.all(p["lane"][ids] == np.arange(k))
    for name in ("host", "split", "goal_id", "mass_ratio", "case"):
        if name in p:
            assert np.all(p[name][ids] == p[name][ids[:, :1]])
    if "donor" in p:
        ids = ids[:, 2:]
    return ids


def audit(p, y):
    assert np.array_equal(p["lane"], y["lane"]) and np.array_equal(p["host"], y["host"])
    for i in np.unique(p["host"] // 5):
        assert len(np.unique(p["split"][p["host"] // 5 == i])) == 1
    assert np.isfinite(p["task"]).all()
    for key in EVENTS + ("effect_50",):
        assert np.isfinite(y[key]).all()
    assert np.all(y["stable"] <= y["joint"]) and not np.any(y["fall"] & y["stable"])
    if "mass_ratio" in p:
        a = y["mass_kg"] / p["mass_ratio"]
        assert a.std() < 0.001
    assert p["active"].all()


def net(size, output=D):
    return nn.Sequential(
        nn.Linear(size, 128),
        nn.LayerNorm(128),
        nn.SiLU(),
        nn.Dropout(0.08),
        nn.Linear(128, 96),
        nn.SiLU(),
        nn.Linear(96, output + len(HORIZONS) * E),
    )


def reframe_effects(e, b):
    """Transform translations and rotation logs into right-handed scorer axes.

    The two scalar channels (height, load) are invariant. This transformation is
    essential because equal inputs from different sides of a symmetric table
    otherwise have contradictory supervised displacement targets.
    """
    out = e.copy()
    out[..., :6] = rotate(e[..., :6], b).reshape(*e.shape[:-1], 6)
    return out


def pack(p, y, blind=False, labels=EVENTS, canonical=True, control=None):
    audit(p, y)
    ix = group_ids(p)
    e, mask = physical(y)
    if canonical:
        e = reframe_effects(e, axes(p["task"]))
    x = observations(p, blind=blind, dim=int(y["command_dim"]), control=control)
    posture = p["task"][:, :53]
    return [a[ix] for a in (x, posture, event_matrix(y, labels), e, mask, p["split"])]


def fit(pairs, kind="effects", seeds=(3, 17, 38), epochs=110, canonical=True):
    """Prediction loss + within-task listwise likelihood. Validation decides the stopping epoch."""
    profile = {str(y["physics"]) for _, y in pairs}
    dim = {int(y["command_dim"]) for _, y in pairs}
    actor = {str(y["checkpoint"]) for _, y in pairs}
    assert len(profile) == len(dim) == len(actor) == 1
    labels = RELIABILITY if all("lost_lift" in y for _, y in pairs) else EVENTS
    if all("supported_lift" in y for _, y in pairs):
        labels = SETTLED if all("settled_request" in y for _, y in pairs) else SUPPORT
    width = len(labels)
    data = [pack(p, y, kind == "blind", labels, canonical, kind) for p, y in pairs]
    x, j, s, e, m, v = [torch.from_numpy(np.concatenate(t)) for t in zip(*data)]
    assert (v == v[:, :1]).all()
    fit, valid = v[:, 0] == 0, v[:, 0] == 1
    assert fit.any() and valid.any()
    # Fit the pose transform on *training* starts only. Repeated candidates
    # must not be treated as independent initial poses.
    j0 = j[fit, 0]
    mean = j0.mean(0)
    _, _, vt = torch.linalg.svd(j0 - mean, full_matrices=False)
    B = vt[:6].T.contiguous()
    x = torch.cat([x, (j - mean) @ B], -1)
    mu = x[fit].flatten(0, 1).mean(0)
    sd = x[fit].flatten(0, 1).std(0).clamp_min(0.015)
    x = ((x - mu) / sd).clamp(-4, 4)
    u = torch.from_numpy(utility(s.numpy()))
    target = torch.softmax(1.7 * u, 1)
    states = []
    stops = []
    weights = torch.from_numpy(utility(np.eye(width, dtype="f")))
    train_idx = torch.where(fit)[0]
    val_idx = torch.where(valid)[0]

    def loss(f, idx):
        z = f(x[idx])
        logits = z[..., :width]
        effect = z[..., width:].unflatten(-1, (len(HORIZONS), E))
        regression = F.smooth_l1_loss(effect, e[idx], reduction="none", beta=0.4).mean(
            -1
        )
        regression = (regression * m[idx]).sum() / m[idx].sum().clamp_min(1)
        class_loss = F.binary_cross_entropy_with_logits(logits, s[idx])
        rank = logits.sigmoid() @ weights
        order = -(F.log_softmax(1.7 * rank, 1) * target[idx]).sum(1).mean()
        return (
            class_loss + 0.22 * order + (0.55 * regression if kind != "score" else 0.0)
        )

    for seed in seeds:
        torch.manual_seed(seed)
        f = net(x.size(-1), width)
        opt = torch.optim.AdamW(f.parameters(), lr=0.002, weight_decay=0.01)
        best = 1e6
        for epoch in range(epochs):
            f.train()
            for idx in train_idx[torch.randperm(len(train_idx))].split(48):
                l = loss(f, idx)
                opt.zero_grad(set_to_none=True)
                l.backward()
                torch.nn.utils.clip_grad_norm_(f.parameters(), 1.0)
                opt.step()
            with torch.no_grad():
                f.eval()
                metric = loss(f, val_idx).item()
                if metric < best:
                    best = metric
                    stop = epoch
                    best_state = {k: v.clone() for k, v in f.state_dict().items()}
            if epoch >= stop + 24:
                break
        states.append(best_state)
        stops.append(stop)
    return {
        "kind": kind,
        "events": labels,
        "canonical_axes": canonical,
        "actor": actor.pop(),
        "profile": profile.pop(),
        "dim": dim.pop(),
        "states": states,
        "mu": mu,
        "sd": sd,
        "B": B,
        "mean": mean,
        "epochs": stops,
        "train_cases": int(fit.sum()),
        "val_cases": int(valid.sum()),
    }


@torch.no_grad()
def infer(p, ck):
    if "rank" in ck:
        from select_rank import predict
        prior = infer(p, {k: v for k, v in ck.items() if k != "rank"})
        return predict(p, prior, ck["rank"])
    if 'rerank' in ck:
        from intent_score import predict
        parent={k:v for k,v in ck.items() if k!='rerank'}
        return predict(p,infer(p,parent),ck['rerank'])
    width = len(ck.get("events", EVENTS))
    x = torch.from_numpy(observations(p, ck["kind"] == "blind", ck["dim"], ck["kind"]))
    j = torch.from_numpy(p["task"][:, :53])
    x = torch.cat([x, (j - ck["mean"]) @ ck["B"]], -1)
    x = ((x - ck["mu"]) / ck["sd"]).clamp(-4, 4)
    f = net(x.size(-1), width).eval()
    pred = []
    for state in ck["states"]:
        f.load_state_dict(state)
        pred.append(f(x))
    z = torch.stack(pred)
    event = z[..., :width].sigmoid().numpy()
    e = z[..., width:].unflatten(-1, (len(HORIZONS), E)).numpy() * SCALE
    e = e.mean(0)
    if ck.get("canonical_axes", False):
        e = reframe_effects(e, axes(p["task"]).transpose(0, 2, 1))
    score = utility(event)
    return {
        "events": event.mean(0),
        "effects": e,
        "utility": score.mean(0),
        "uncertainty": score.std(0),
    }


def forecast_errors(y, pred, ids):
    report = {}
    for j, h in enumerate(HORIZONS):
        ok = y[f"valid_{h}"][ids]
        ref = y[f"effect_{h}"][ids[ok]]
        if not len(ref):
            continue
        z = pred["effects"][ids[ok], j]
        angle = (
            Rotation.from_rotvec(ref[:, 3:6]).inv() * Rotation.from_rotvec(z[:, 3:6])
        ).magnitude()
        report[h] = {
            "samples": len(z),
            "translation_cm": float(
                100 * np.linalg.norm(ref[:, :3] - z[:, :3], axis=1).mean()
            ),
            "angle_deg": float(np.rad2deg(angle).mean()),
            "height_cm": float(100 * np.abs(ref[:, 6] - z[:, 6]).mean()),
            "dual_fraction_mae": float(np.abs(ref[:, 7] - z[:, 7]).mean()),
        }
    return report


METRICS = (
    "contact",
    "aligned",
    "first_region",
    "settled_request",
    "settled_joint",
    "clean_contact",
    "goal",
    "joint",
    "first_joint",
    "aligned_joint",
    "stable",
    "end_stable",
    "quiet_end",
    "retained_lift",
    "supported_lift",
    "end_supported",
    "end_high",
    "dropped",
    "tipped",
    "yaw_miss",
    "lost_lift",
    "clean_hold",
    "carry",
    "height_only",
    "partial",
    "faithful_partial",
    "slide",
    "fall",
    "early_both",
    "prior_loaded",
    "other_then_requested",
    "loaded_progress",
    "min_m",
    "end_m",
    "held_lift",
)


def summarize(y, idx):
    return {k: round(float(y[k][idx].mean()), 5) for k in METRICS if k in y}


def summarize_scores(p, y, pred, split=2, extra=None):
    ix = group_ids(p)
    ix = ix[p["split"][ix[:, 0]] == split]

    def top(r):
        return ix[np.arange(len(ix)), np.argmax(r[ix], axis=1)]

    true = utility(event_matrix(y))
    selected = {"uniform": ix, "first": ix[:, 0], "geometry": top(p["quality"])}
    if extra:
        selected.update({key: top(value) for key, value in extra.items()})
    selected.update({"effects": top(pred["utility"]), "hindsight": top(true)})
    result = {"cases": len(ix), "forecast": forecast_errors(y, pred, ix.flatten())}
    for name, rows in selected.items():
        result[name] = {
            **summarize(y, rows),
            "utility": round(float(true[rows].mean()), 4),
        }
    return result, selected


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("groups", nargs="+", type=Path)
    a.add_argument("--actor", default="wrist")
    a.add_argument("--epochs", type=int, default=110)
    args = a.parse_args()
    torch.set_num_threads(3)
    pairs = []
    for d in args.groups:
        log = d / (args.actor + "_physics_errors.log")
        assert not log.is_file() or not log.stat().st_size, f"invalid physics {d}"
        pairs.append((read(d / "pool.npz"), read(d / (args.actor + ".npz"))))
    args.out.mkdir(parents=True, exist_ok=True)
    models = {}
    for kind in ("blind", "score", "effects"):
        ck = fit(pairs, kind, epochs=args.epochs)
        torch.save(ck, args.out / (kind + ".pt"))
        models[kind] = ck
        print(kind, ck["train_cases"], ck["val_cases"], ck["epochs"], flush=True)
    report = {}
    for d, (p, y) in zip(args.groups, pairs):
        pred = {k: infer(p, model) for k, model in models.items()}
        extra = {k: v["utility"] for k, v in pred.items() if k != "effects"}
        np.savez(args.out / (d.name + "_forecast.npz"), **pred["effects"], **extra)
        for split in (1, 2):
            if not np.any(p["split"] == split):
                continue
            stats, _ = summarize_scores(p, y, pred["effects"], split, extra)
            report[f"{d.name}_split{split}"] = stats
            print(
                d.name,
                split,
                "joint/stable/partial",
                {
                    k: [v[x] for x in ("joint", "stable", "partial")]
                    for k, v in stats.items()
                    if k not in ("forecast", "cases")
                },
            )
    (args.out / "scores.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
