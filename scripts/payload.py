"""Physical load sweep. Fixed cue, reranking, and replanning use equal K.

Mass capability is a response curve for this actor and this task. A single
maximum mass is inappropriate when grasps are non-monotone. The nominal
duplicate quantifies simulator disagreement. Never select on test execution.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

RATIOS = np.asarray([0.65, 0.85, 1, 1.30, 1.6, 2.0], dtype="f")
K = 8
NOMINAL = 1.26648605
METRICS = (
    "contact",
    "settled_request",
    "joint",
    "first_joint",
    "stable",
    "quiet_end",
    "supported_lift",
    "end_supported",
    "height_only",
    "fall",
    "tipped",
    "lost_lift",
    "requested_held_lift",
)


def forecast_loads(out, head):
    """What would this *same* selected request do on the six other load tests?

    This is a frozen selector forward pass. No simulation and no new proposals.
    The high endpoint (2x) is an extrapolation, not a certified load limit.
    """
    from outcomes import infer

    keys = ("task", "clock", "center", "arm", "detail")
    if "rank" in head:
        keys += ("path", "miss", "penetration")
    n = len(out["clock"])
    states = {k: np.repeat(out[k], len(RATIOS), axis=0) for k in keys}
    states["mass_ratio"] = np.tile(RATIOS, n)
    result = infer(states, head)
    extra = {}
    if "success_prob" in result:
        extra["load_success_prob"] = result["success_prob"].reshape(n, len(RATIOS), -1)
    return {
        **extra,
        "load_grid_kg": np.broadcast_to(RATIOS * NOMINAL, (n, len(RATIOS))).copy(),
        "load_events": result["events"].reshape(n, len(RATIOS), -1),
        "load_effects": result["effects"].reshape(
            n, len(RATIOS), *result["effects"].shape[1:]
        ),
    }


def calibration(true, prediction, hosts):
    """Compare against a stronger control that knows the task and grasp but sees m=1."""
    from trial_report import cluster

    assert true.shape == prediction.shape == (len(hosts), len(RATIOS), K)
    j = int(np.where(RATIOS == 1)[0][0])
    brier = (prediction - true) ** 2
    same = (prediction[:, j : j + 1] - true) ** 2
    held_groups = hosts // 5
    improvement = cluster(same.mean((1, 2)), brier.mean((1, 2)), held_groups)
    # Pair different loads on the very same command. Count all cases that
    # change label. A method blind to load earns 0.5 on every such pair.
    a, b = np.triu_indices(len(RATIOS), 1)
    diff = true[:, a].astype(int) - true[:, b].astype(int)
    w = diff != 0
    gap = (prediction[:, a] - prediction[:, b]) * diff
    return {
        "hit_rate": true.mean((0, 2)).tolist(),
        "mean_prediction": prediction.mean((0, 2)).tolist(),
        "brier": float(brier.mean()),
        "nominal_brier": float(same.mean()),
        "reduction": improvement,
        "flipped_pairs": int(w.sum()),
        "ordered": float((np.sign(gap[w]) * 0.5 + 0.5).mean()) if w.any() else None,
    }


def choices(prob, events, labels):
    """Shape: starts x loads x [nominal, measured] x candidates."""
    ix = RATIOS.tolist().index(1.0)
    n = len(prob)
    assert prob.shape == (n, len(RATIOS), 2, K)
    np.testing.assert_allclose(prob.sum(-1), 1.0, atol=1e-5)
    np.testing.assert_allclose(prob[:, ix, 0], prob[:, ix, 1], atol=2e-5)
    fixed = prob[:, ix, 0].argmax(-1)
    # A preference for first raising the load with support, then maintaining it.
    # Preserve the geometric eligibility mask of the original rule.
    w = {
        "supported_lift": 1.0,
        "end_supported": 0.65,
        "stable": 0.35,
        "fall": -1.0,
        "tipped": -0.35,
    }
    score = sum(v * events[..., labels.index(key)] for key, v in w.items())
    valid = np.where(prob > 0, score, -np.inf)
    return {
        "fixed": np.broadcast_to(fixed[:, None], (n, len(RATIOS))),
        "rerank": prob[:, :, 0].argmax(-1),
        "regenerate": K + prob[:, :, 1].argmax(-1),
        "support": K + valid[:, :, 1].argmax(-1),
    }


def make(root, d, seed=9307):
    import torch
    from campaign import goals, initial, pack_external
    from deploy import task
    from generate import load, physical_set, posterior
    from trial import external

    torch.set_num_threads(3)
    with np.load(root / "factor/pool.npz") as p:
        hosts = np.unique(p["host"][p["split"] == 2])
    m = root / "refreshed"
    ck, head = load(m / "response_flow.pt"), load(m / "effects.pt")
    assert ck["actor"] == head["actor"] and ck["profile"] == head["profile"] == "weave"
    n = len(hosts)
    z = initial(hosts)
    # Same reset range as transfer, with a new predeclared seed, 50 cm target.
    external(z, seed, "transfer")
    g, q = goals(z, (0.45, 0.50, 45))[1]
    c = task(dict(z, goal_pos_w=g, goal_quat_w=q))
    h, a = np.indices((n, len(RATIOS))).reshape(2, -1)
    clock = np.full(len(h), 165, dtype="i8")
    varying = physical_set(
        c[h],
        RATIOS[a],
        clock,
        ck,
        K,
        seed + 1,
        np.load("configs/links.npz"),
        noise_group=h,
    )
    nominal = np.where(a == np.where(RATIOS == 1)[0][0])[0][h]
    p = {}
    for key, v in varying.items():
        x = v.reshape(len(h), K, *v.shape[1:])
        p[key] = np.concatenate([x[nominal], x], 1).reshape(-1, *v.shape[1:])
    # Give both sets the TRUE mass for ranking. The fixed baseline reuses
    # its original choice made at nominal mass, never sees the deployment load.
    p["mass_ratio"] = np.repeat(RATIOS[a], 2 * K)
    for key in ("center", "detail", "clip"):
        s = p[key].reshape(n, len(RATIOS), 2, K, -1)
        np.testing.assert_array_equal(
            s[:, :, 0], np.broadcast_to(s[:, :1, 0], s[:, :, 0].shape)
        )
    f = posterior(p, head, 2 * len(h))
    events = f["events"].reshape(n, len(RATIOS), 2, K, -1)
    prob = f["prob"].reshape(n, len(RATIOS), 2, K)
    labels = list(head["events"])
    selected = choices(prob, events, labels)
    case = np.repeat(np.arange(len(h)), 2 * K)
    hh = h[case]
    lane = np.tile(np.arange(2 * K), len(h))
    # Film all held starts and masses for the same fixed cue, plus replanning.
    film = np.zeros(len(case), bool)
    for key in ("fixed", "regenerate"):
        film[2 * K * np.arange(len(h)) + selected[key].ravel()] = True
    p.update(pack_external(z, hh, g[hh], q[hh]))
    p.update(
        host=hosts[hh],
        split=np.full_like(hh, 2),
        lane=lane,
        case=case,
        goal_id=np.ones_like(hh),
        mode_id=lane % K,
        film=film,
        policy=np.asarray(ck["actor"]),
    )
    d.mkdir(exist_ok=True)
    np.savez(d / "pool.npz", **p)
    np.savez(
        d / "decisions.npz",
        **selected,
        labels=np.asarray(labels),
        pred=events,
        hosts=hosts,
        abstain=f["abstain"],
        prob=prob,
        seed=np.asarray(seed),
    )
    (d / "precommit.sha256").write_text(digests(d))
    print(
        n,
        "held starts,",
        len(case),
        "episodes. Unsupported sets:",
        int(f["abstain"].sum()),
    )


def digests(d):
    return "".join(
        hashlib.sha256((d / name).read_bytes()).hexdigest() + "  " + name + "\n"
        for name in ("pool.npz", "decisions.npz")
    )


def report(d, actor):
    assert (d / "precommit.sha256").read_text() == digests(d)
    assert (d / (actor + "_physics_errors.log")).stat().st_size == 0
    p = np.load(d / "pool.npz")
    a = np.load(d / "decisions.npz")
    y = np.load(d / (actor + ".npz"))
    assert Path(str(y["checkpoint"])).samefile(str(p["policy"]))
    for key in ("lane", "host"):
        np.testing.assert_array_equal(p[key], y[key])
    np.testing.assert_allclose(y["mass_kg"], NOMINAL * p["mass_ratio"], atol=6e-6)
    n = len(a["hosts"])
    shape = (n, len(RATIOS), 2 * K)
    masks = {key: y[key].reshape(shape) for key in METRICS if key in y}
    results = {
        "starts": n,
        "families": len(np.unique(a["hosts"] // 5)),
        "mass_kg": (RATIOS * NOMINAL).round(4).tolist(),
        "ratios": RATIOS.tolist(),
        "abstain_sets": int(a["abstain"].sum()),
        "nominal_disagreements": {},
        "method": {},
    }

    def take(v, c):
        return np.take_along_axis(v, c[..., None], axis=-1)[..., 0]

    ix = np.where(RATIOS == 1)[0][0]
    pred = a["pred"].reshape((*shape, -1))
    results["calibration"] = {
        k: calibration(
            masks[k][:, :, :K], pred[:, :, :K, list(a["labels"]).index(k)], a["hosts"]
        )
        for k in ("joint", "stable", "supported_lift", "end_supported")
    }
    for key in ("fixed", "rerank", "regenerate", "support"):
        picks = a[key]
        r = {k: take(v, picks).astype("f").mean(0).tolist() for k, v in masks.items()}
        r["changed_latent"] = ((picks % K) != a["fixed"]).mean(0).tolist()
        for k in ("joint", "supported_lift", "end_supported"):
            r["expected_" + k] = (
                take(pred[..., a["labels"].tolist().index(k)], picks).mean(0).tolist()
            )
        results["method"][key] = r
        print(
            key,
            "support then final",
            *[
                np.rint(np.asarray(r[k]) * n).astype(int).tolist()
                for k in ("supported_lift", "end_supported")
            ],
        )
    for k, v in masks.items():
        if k == "requested_held_lift":
            continue
        results["nominal_disagreements"][k] = int((v[:, ix, :K] != v[:, ix, K:]).sum())
    ok = masks["supported_lift"][:, :, :K].astype(int)
    # All eight fixed commands per start; no success-conditioned denominator.
    results["fixed_cues"] = n * K
    results["nonmonotone_fixed"] = int((np.diff(ok, axis=1) > 0).any(1).sum())
    results["always_supported"] = int((ok.min(1) > 0).sum())
    results["never_supported"] = int((ok.max(1) == 0).sum())
    results["survival_prefix"] = np.minimum.accumulate(ok, axis=1).sum((0, 2)).tolist()
    (d / "summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--actor", default="program")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    directory = a.root / "payload"
    if a.report:
        report(directory, a.actor)
    else:
        make(a.root, directory)
