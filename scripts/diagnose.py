"""Paired event audit. Data are grouped by host; masses and candidates are interventions."""

import argparse
import json
from pathlib import Path

import numpy as np
from outcomes import audit, read
from trial_report import cluster

EVENTS = (
    "contact",
    "first_region",
    "settled_request",
    "settled_joint",
    "first_aligned",
    "aligned",
    "other_then_requested",
    "exclusive",
    "goal",
    "joint",
    "first_joint",
    "exclusive_joint",
    "aligned_joint",
    "stable",
    "first_stable",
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
    "stable_loaded",
    "physical_lift",
    "carry",
    "slide",
    "partial_motion",
    "partial",
    "first_partial",
    "height_only",
    "clean_contact",
    "clean_joint",
    "fall",
)


def subset(y, rows):
    z = {
        key: y[key][rows] for key in y if y[key].ndim and len(y[key]) == len(y["host"])
    }
    return z


def rates(y, rows):
    z = subset(y, rows)
    counts = {k: int(z[k].sum()) for k in EVENTS if k in z}
    early = z["first_phase"][z["first_loaded_tick"] >= 0]
    counts.update(
        {
            "n": int(z["contact"].size),
            "no_load": int((z["first_loaded_tick"] < 0).sum()),
            "any_load_no_cue": int(
                ((z["first_loaded_tick"] >= 0) & ~z["contact"]).sum()
            ),
            "hit_no_joint": int((z["contact"] & ~z["joint"]).sum()),
            "joint_but_lost": int((z["joint"] & ~z["stable"]).sum()),
            "median_first_load_s": float(np.median(early) / 50) if len(early) else None,
            "median_minimum_cm": float(np.median(z["min_m"]) * 100),
            "median_end_cm": float(np.median(z["end_m"]) * 100),
            "median_held_cm": float(np.median(z["requested_held_lift"]) * 100),
        }
    )
    assert (
        counts["n"]
        == counts["no_load"]
        + counts["any_load_no_cue"]
        + counts["hit_no_joint"]
        + counts["joint"]
    )
    return counts


def paired(y, a, b):
    assert a.shape == b.shape and (y["host"][a] == y["host"][b]).all()

    def compare(x, z):
        return {
            "both": int((x & z).sum()),
            "a_only": int((x & ~z).sum()),
            "b_only": int((~x & z).sum()),
            "neither": int((~x & ~z).sum()),
        }

    stats = {
        k: compare(y[k][a], y[k][b])
        for k in (
            "contact",
            "joint",
            "stable",
            "end_stable",
            "quiet_end",
            "retained_lift",
            "lost_lift",
            "first_joint",
            "aligned_joint",
            "partial",
            "exclusive_joint",
        )
        if k in y
    }
    stats["n"] = len(a)
    return stats


def modes(p, y, ok):
    ix = np.flatnonzero(ok & (p["lane"] == 0))
    assert (p["lane"][ix + 3] == 3).all() and (p["lane"].max() == 3)
    for key in ("goal", "quat", "task", "clock", "detail", "center"):
        np.testing.assert_allclose(p[key][ix], p[key][ix + 3])
    s = {
        name: rates(y, ix + i)
        for i, name in enumerate(("native", "donor", "prior_first", "native_repeat"))
    }
    s["paired"] = paired(y, ix, ix + 1)
    s["repeat"] = paired(y, ix, ix + 3)
    s["donor_minus_native"] = {
        k: cluster(y[k][ix + 1], y[k][ix], p["host"][ix] // 5)
        for k in ("contact", "joint", "first_joint", "stable")
    }
    s["paired"]["both_exclusive_first"] = int(
        (
            y["exclusive_joint"][ix]
            & y["exclusive_joint"][ix + 1]
            & y["first_joint"][ix]
            & y["first_joint"][ix + 1]
        ).sum()
    )
    return s


def factor(p, y, ok):
    ratios = np.sort(np.unique(p["mass_ratio"]))

    def rows(j, m):
        idx = np.flatnonzero(ok & (p["goal_id"] == j) & (p["mass_ratio"] == m))
        idx = idx[np.lexsort((p["lane"][idx], p["host"][idx]))]
        assert len(
            np.unique(np.stack([p["host"][idx], p["lane"][idx]], -1), axis=0)
        ) == len(idx)
        return idx

    nominal = rows(0, 1.0)
    s = {}
    for m in ratios:
        a, b, c = (rows(j, m) for j in range(3))
        for key in (
            "center",
            "active",
            "arm",
            "detail",
            "path",
            "clock",
            "clip",
            "reset_root_pos_w",
            "reset_joint_pos",
            "reset_object_pos_w",
            "reset_object_quat_w",
        ):
            for group in (a, b, c):
                np.testing.assert_array_equal(p[key][nominal], p[key][group])
        pair = paired(y, a, b)
        xy = y["slide"][a]
        lift = y["height_only"][b]
        pair["slide_and_raise"] = int((xy & lift).sum())
        pair["low_slide_and_raise"] = int(
            (xy & lift & (y["clearance_peak"][a] <= 0.05)).sum()
        )
        for target in ("supported_lift", "end_supported", "partial", "first_joint"):
            if target in y:
                pair["slide_and_" + target] = int(
                    (xy & y[target][b] & (y["clearance_peak"][a] <= 0.05)).sum()
                )
        pair["lift_not_strict_at_end"] = int((lift & ~y["end_stable"][b]).sum())
        pair["first_slide_and_raise"] = int(
            (xy & lift & y["first_region"][a] & y["first_region"][b]).sum()
        )
        pair["hit_both_fail_lift_only"] = int(
            (y["contact"][b] & ~y["joint"][b] & y["joint"][a]).sum()
        )
        s[f"mass_{m:.2f}"] = {
            "kg": float(y["mass_kg"][a].mean()),
            "xy": rates(y, a),
            "lift": rates(y, b),
            "turn": rates(y, c),
            "pair": pair,
        }
    lift = np.stack([rows(1, m) for m in ratios], 1)
    # Observed success at individual tested loads is not a maximum capacity.
    s["load_response"] = {}
    for key in (
        "contact",
        "height_only",
        "physical_lift",
        "supported_lift",
        "end_supported",
        "first_joint",
        "joint",
        "stable",
        "partial",
    ):
        if key not in y:
            continue
        pass_ = y[key][lift]
        s["load_response"][key] = {
            "n": len(pass_),
            "counts": pass_.sum(0).tolist(),
            "all_pass": int(pass_.all(1).sum()),
            "none_pass": int((~pass_).all(1).sum()),
            "heavier_only": int((pass_[:, 1:] & ~pass_[:, :-1]).any(1).sum()),
            "lighter_only": int((~pass_[:, 1:] & pass_[:, :-1]).any(1).sum()),
        }
    return s


def run(path, actor):
    log = path / (actor + "_physics_errors.log")
    assert log.is_file() and log.stat().st_size == 0
    p = read(path / "pool.npz")
    y = read(path / (actor + ".npz"))
    audit(p, y)
    analyze = modes if "donor" in p else factor
    stats = {
        "actor": str(y["checkpoint"]),
        "physics": str(y["physics"]),
        "command": int(y["command_dim"]),
    }
    for v, k in ((None, "all"), (0, "train"), (1, "val"), (2, "held")):
        ok = np.ones_like(p["split"], bool) if v is None else p["split"] == v
        if not ok.any():
            continue
        stats[k] = analyze(p, y, ok)
        item = stats[k]
        if analyze is factor:
            item = item["mass_1.00"]
            pair = item["pair"]
            print(
                k,
                pair["n"],
                "fixed requests, joint",
                pair["joint"],
                "stable both",
                pair["stable"]["both"],
                "strict slide and approximate raise",
                pair["low_slide_and_raise"],
            )
        else:
            print(
                k,
                [
                    [
                        item[c][f]
                        for f in (
                            "n",
                            "contact",
                            "first_region",
                            "joint",
                            "first_joint",
                            "stable",
                        )
                    ]
                    for c in ("native", "donor", "prior_first")
                ],
                "both",
                item["paired"]["joint"]["both"],
            )
    (path / (actor + "_diagnosis.json")).write_text(
        json.dumps(stats, indent=2, allow_nan=False)
    )
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--actor", default="wrist")
    args = ap.parse_args()
    run(args.path, args.actor)
