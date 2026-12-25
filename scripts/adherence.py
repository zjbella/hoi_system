"""Causal A vs B contact preference from measured contact patches.

This metric fixes first load independently of either target. No searching for
the easiest point or time in a rollout. An inactive or missed trace is kept as
a failure; distances/gains are reported on the explicitly stated denominators.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from trial_report import cluster


def patches(trace, timed):
    f = trace["force"].astype("f").reshape(*trace["force"].shape[:2], 2, 6)
    xyz = trace["patch"].astype("f").reshape(*f.shape, 3)
    n = f.shape[1]
    ticks = np.arange(len(f))[:, None] + 1
    valid = ticks <= trace["length"]
    if timed:
        valid &= (ticks >= trace["clock"] - 10) & (ticks <= trace["clock"] + 20)
    load = f > 1
    ok = valid & load.any(-1).all(-1)
    hits = ok[:-2] & ok[1:-1] & ok[2:]
    hit = hits.any(0)
    start = hits.argmax(0)
    ids = start[None] + np.arange(3)[:, None]
    lanes = np.arange(n)
    w = np.where(load, f, 0)[ids, lanes]
    loc = np.where(w[..., None] > 0, xyz[ids, lanes], 0.0)
    assert np.isfinite(loc[:, hit]).all()
    m = (w[..., None] * loc).sum((0, 3)) / w.sum((0, 3))[..., None].clip(1e-6)
    m[~hit] = np.nan
    return start + 1, hit, m


def preference(center, patch, hit, a, b, fa):
    """a and b are paired lane indices, the first two lanes always carry targets."""
    # Domain is only the two held-out requests from the same real initial condition.
    targetA = center[a]
    targetB = center[a + 1]
    x, y = patch[a], patch[b]

    def distance(u, v):
        return np.linalg.norm(u - v, axis=-1).mean(-1)

    separation = distance(targetA, targetB)
    aa, ab, ba, bb = (
        distance(u, v)
        for u, v in [(x, targetA), (x, targetB), (y, targetA), (y, targetB)]
    )
    ha, hb = hit[a], hit[b]
    paired = ha & hb
    d = targetB - targetA
    ratio = ((y - x) * d).sum((1, 2)) / (d**2).sum((1, 2)).clip(min=1e-8)
    # Positive because applying B should preferentially move both loaded centers towards B.
    keep = paired & (separation >= 0.05)

    def mean(u, sel):
        return float(np.mean(u[sel])) if sel.any() else None

    result = {
        "n": len(a),
        "both_loaded": int(paired.sum()),
        "separated_5cm": int((separation >= 0.05).sum()),
        "observable_pairs": int(keep.sum()),
        "a_nearer_a": int((ha & (aa < ab)).sum()),
        "b_nearer_b": int((hb & (bb < ba)).sum()),
        "both_prefer_own": int((paired & (aa < ab) & (bb < ba)).sum()),
        "both_margin_2cm": int((paired & (aa + 0.02 < ab) & (bb + 0.02 < ba)).sum()),
        "A_to_A_cm": mean(100 * aa, ha),
        "A_to_B_cm": mean(100 * ab, ha),
        "B_to_A_cm": mean(100 * ba, hb),
        "B_to_B_cm": mean(100 * bb, hb),
        "separation_cm": mean(100 * separation, np.ones_like(ha)),
        "gain": mean(ratio, keep),
        "paired_shift_cm": mean(100 * distance(x, y), paired),
    }
    if keep.any():
        result["movement_along_cue"] = cluster(ratio[keep], 0.0, fa[keep])
    return result, ratio, keep


def report(d, actor):
    z = np.load(d / (actor + ".trace.npz"))
    p = np.load(d / "pool.npz")
    y = np.load(d / (actor + ".npz"))
    assert not (d / (actor + "_physics_errors.log")).stat().st_size
    rows = z["rows"]
    a = np.arange(0, len(rows), 4)
    c = p["center"][rows]
    assert len(a) == 19 and (p["split"][rows] == 2).all()
    np.testing.assert_array_equal(z["lane"], np.tile(np.arange(4), len(a)))
    for key in ("goal", "quat", "clock", "host", "task"):
        np.testing.assert_allclose(p[key][rows], p[key][rows[::4]].repeat(4, 0))
    np.testing.assert_allclose(c[a], c[a + 3])
    np.testing.assert_allclose(
        z["state"][0], z["state"][0, ::4].repeat(4, 0), atol=2e-4
    )
    family = p["host"][rows[a]] // 5
    out = {}
    for name, window in [("first_dual", False), ("timed_dual", True)]:
        start, hit, m = patches(z, window)
        comp, g, both = preference(c, m, hit, a, a + 1, family)
        dup, r, again = preference(c, m, hit, a, a + 3, family)
        joint = y["joint"][rows]
        keep = both & again
        records = []
        for j, t in enumerate(a):
            results = []
            for i in (t, t + 1, t + 3):
                if not hit[i]:
                    results.append(None)
                    continue
                u, v = [
                    float(100 * np.linalg.norm(m[i] - c[k], axis=1).mean())
                    for k in (t, t + 1)
                ]
                results.append(
                    {
                        "tick": int(start[i]),
                        "dA_cm": u,
                        "dB_cm": v,
                        "nearest": "A" if u < v else "B",
                        "joint": bool(joint[i]),
                    }
                )
            records.append(
                {
                    "host": int(p["host"][rows[t]]),
                    "A": results[0],
                    "B": results[1],
                    "repeat_A": results[2],
                }
            )
        comp["own_and_joint_both"] = sum(
            all(
                o and o["nearest"] == k and o["joint"]
                for k, o in [("A", t["A"]), ("B", t["B"])]
            )
            for t in records
        )
        out[name] = {
            "requested": comp,
            "sham_B_is_repeat_A": dup,
            "paired_gain_over_repeat": cluster(g[keep], r[keep], family[keep])
            if keep.any()
            else None,
            "common_n": int(keep.sum()),
            "episodes": records,
        }
        print(
            actor,
            name,
            "n",
            len(a),
            "own",
            "both",
            comp["both_prefer_own"],
            "and joint",
            comp["own_and_joint_both"],
            "gain",
            comp["gain"],
            "repeat",
            dup["gain"],
            "n observed all",
            int(keep.sum()),
        )
    (d / (actor + "_preference.json")).write_text(
        json.dumps(out, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--actor", required=True)
    args = parser.parse_args()
    report(args.directory, args.actor)
