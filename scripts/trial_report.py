"""Read precommitted choices from an external trial. Does not fit anything.

Bootstrap by source motion family (all its variants, tasks and payloads travel
together). Intervals describe sensitivity to a small number of families only.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from outcomes import audit, forecast_errors, group_ids, read

LABELS = ("xy", "lift", "yaw")
FIELDS = (
    "contact",
    "aligned",
    "first_region",
    "settled_request",
    "settled_joint",
    "first_aligned",
    "goal",
    "joint",
    "first_joint",
    "aligned_joint",
    "stable",
    "end_stable",
    "quiet_end",
    "stable_loaded",
    "retained_lift",
    "lost_lift",
    "supported_lift",
    "end_supported",
    "end_high",
    "dropped",
    "tipped",
    "yaw_miss",
    "partial",
    "height_only",
    "slide",
    "fall",
    "early_other",
    "other_then_requested",
    "requested_held_lift",
    "min_m",
    "end_m",
)


def cluster(values, ref, family, count=4000):
    unique, ids = np.unique(family, return_inverse=True)
    weights = np.bincount(ids)
    delta = np.asarray(values, dtype=np.float64) - np.asarray(ref, dtype=np.float64)
    total = np.bincount(ids, weights=delta)
    sample = np.random.default_rng(852).integers(len(unique), size=(count, len(unique)))
    means = total[sample].sum(1) / weights[sample].sum(1)
    return {
        "families": len(unique),
        "delta": float(delta.mean()),
        "lo": float(np.quantile(means, 0.025)),
        "hi": float(np.quantile(means, 0.975)),
        "per_family": dict(zip(map(str, unique), (total / weights).tolist())),
    }


def verify(d, actor):
    if (d / (actor + "_physics_errors.log")).stat().st_size:
        raise ValueError("PhysX capacity errors")
    for line in (d / "precommit.sha256").read_text().splitlines():
        digest, file = line.split()
        assert hashlib.sha256((d / file).read_bytes()).hexdigest() == digest
    p = read(d / "pool.npz")
    y = read(d / (actor + ".npz"))
    a = read(d / "decisions.npz")
    audit(p, y)
    assert str(y["physics"]) == str(a["profile"]) and str(y["checkpoint"]) == str(
        p["policy"]
    )
    return p, y, a


def selections(p, y, a):
    ids = group_ids(p)
    k = ids.shape[1] // len(a["methods"])
    # 8-way and pooled policies remain separate. Uniform scores are exact expectations.
    sel = {}
    case = np.arange(len(ids))
    for name in ("first", "rule"):
        sel[name] = ids[case, a[name]]
    for j, m in enumerate(a["methods"]):
        sel[m + "_uniform"] = ids[:, j * k : (j + 1) * k]
        sel[m + "_first"] = ids[:, j * k]
        for variant in ("geometric", "blind", "score", "effects"):
            name = m + "_" + variant
            sel[name] = ids[case, a[name]]
    for variant in ("blind", "score", "effects"):
        name = "union_" + variant
        sel[name] = ids[case, a[name]]
    return ids, sel


def opportunity(rows, valid, ix, active, outcome):
    """Partition every task by its observed best alternative under a fixed budget.

    A single trial per candidate gives an empirical ceiling, not an impossibility
    result. Rejecting a whole pool counts as a miss at deployment.
    """
    selected = outcome[ix] & active
    has = (outcome[rows] & valid).any(1)
    # No cross-pool availability assumptions in this first partition.
    assert np.all(~selected | has)
    return selected, has


def limits(a, y, ids, sub, sel):
    k = ids.shape[1] // len(a["methods"])
    choices = ids[sub]
    name = str(a["methods"][-1])
    valid = a["union_valid"].reshape(ids.shape)[sub]
    own_valid = a[name + "_valid"].reshape(len(ids), k)[sub]
    np.testing.assert_array_equal(valid[:, -k:], own_valid)
    picked = sel[name + "_effects"][sub]
    any_valid = own_valid.any(1)
    np.testing.assert_array_equal(~any_valid, a[name + "_abstain"][sub])
    out = {
        "sampler": name,
        "k": k,
        "n": int(sub.sum()),
        "abstain": int((~any_valid).sum()),
    }
    for key in (
        "joint",
        "stable",
        "first_joint",
        "end_stable",
        "quiet_end",
        "supported_lift",
        "end_supported",
    ):
        if key not in y:
            continue
        hit, own = opportunity(choices[:, -k:], own_valid, picked, any_valid, y[key])
        others = (y[key][choices[:, :-k]] & valid[:, :-k]).any(1)
        by_source = {
            "selected": int(hit.sum()),
            "other_own": int((own & ~hit).sum()),
            "other_pool_only": int((~own & others).sum()),
            "none_observed": int((~own & ~others).sum()),
        }
        assert sum(by_source.values()) == out["n"]
        out[key] = by_source
    lost = any_valid
    failure = {}
    for criterion, label in [
        ("contact", "missed_request"),
        ("joint", "contact_without_goal"),
        ("stable", "reached_without_hold"),
        ("end_stable", "temporary_hold"),
        ("quiet_end", "end_but_moving"),
    ]:
        if criterion not in y:
            continue
        yes = y[criterion][picked]
        failure[label] = int((lost & ~yes).sum())
        lost = lost & yes
    failure["through_all_checks"] = int(lost.sum())
    assert sum(failure.values()) + out["abstain"] == out["n"]
    out["gates"] = failure
    return out


def tables(p, y, a):
    ids, sel = selections(p, y, a)
    rows = ids[:, 0]
    case = p["goal_id"][rows]
    mass = p["mass_ratio"][rows]
    cl = p["host"][rows] // 5
    summary = {}
    for split, split_name in enumerate(["train", "val", "held"]):
        ok = p["split"][rows] == split
        if not ok.any():
            continue
        sets = {"overall": ok}
        sets.update({l: ok & (case == j) for j, l in enumerate(LABELS)})
        sets.update({f"mass_{m:.2f}": ok & (mass == m) for m in np.unique(mass)})
        sets.update(
            {
                f"{l}_mass_{m:.2f}": ok & (case == j) & (mass == m)
                for m in np.unique(mass)
                for j, l in enumerate(LABELS)
            }
        )
        splits = {}
        for label, sub in sets.items():
            n = int(sub.sum())
            stat = {"cases": n, "rows": {}}
            for key, pick in sel.items():
                stat["rows"][key] = {
                    m: float(y[m][pick[sub]].mean()) for m in FIELDS if m in y
                }
            if "union_valid" in a:
                stat["opportunities"] = limits(a, y, ids, sub, sel)
            stat["ceiling"] = {}
            for j, m in enumerate(a["methods"]):
                k = ids.shape[1] // len(a["methods"])
                options = ids[sub, j * k : (j + 1) * k]
                stat["ceiling"][m] = {
                    key: float(y[key][options].any(1).mean())
                    for key in ("joint", "stable", "first_joint", "partial")
                }
                stat["rows"][m + "_effects"]["no_valid"] = float(
                    a[m + "_abstain"][sub].mean()
                )
                stat["rows"][m + "_effects"]["supported_joint"] = float(
                    (
                        y["joint"][sel[m + "_effects"][sub]] & ~a[m + "_abstain"][sub]
                    ).mean()
                )
            if label in ("overall", "xy", "lift", "yaw"):
                stat["contrasts"] = {}
                for test, ref in [
                    ("response_effects", "rule"),
                    ("response_effects", "anchor_effects"),
                    ("response_effects", "response_score"),
                    ("response_effects", "response_uniform"),
                    ("response_effects", "response_blind"),
                    ("anchor_effects", "anchor_uniform"),
                    ("union_effects", "rule"),
                    ("updated_effects", "rule"),
                    ("updated_effects", "updated_uniform"),
                    ("updated_effects", "updated_geometric"),
                    ("updated_effects", "anchor_effects"),
                    ("updated_effects", "updated_score"),
                    ("updated_effects", "updated_blind"),
                    ("updated_effects", "response_effects"),
                    ("updated_uniform", "response_uniform"),
                    ("updated_uniform", "anchor_uniform"),
                ]:
                    if test not in sel:
                        continue
                    comp = {}
                    for name in (
                        "joint",
                        "stable",
                        "partial",
                        "first_joint",
                        "contact",
                        "end_stable",
                        "quiet_end",
                        "end_supported",
                        "supported_lift",
                        "tipped",
                        "lost_lift",
                        "fall",
                    ):
                        if name not in y:
                            continue

                        def per_task(pick, name=name, sub=sub, n=n):
                            return y[name][sel[pick][sub]].reshape(n, -1).mean(1)

                        comp[name] = cluster(per_task(test), per_task(ref), cl[sub])
                        if name in (
                            "joint",
                            "stable",
                            "end_stable",
                            "supported_lift",
                            "end_supported",
                        ):
                            # Keep the old per-sample estimates as audit columns.
                            def delivered(pick, sub=sub, per_task=per_task):
                                value = per_task(pick)
                                m, _, variant = pick.partition("_")
                                if variant in ("effects", "score", "blind"):
                                    value = value * (~a[m + "_abstain"][sub])
                                return value

                            comp["delivered_" + name] = cluster(
                                delivered(test), delivered(ref), cl[sub]
                            )
                    stat["contrasts"][test + " vs " + ref] = comp
                stat["errors"] = {
                    k: forecast_errors(
                        y, {"effects": a["predicted_effects"]}, sel[k][sub].reshape(-1)
                    )
                    for k in (
                        "anchor_effects",
                        "response_effects",
                        "updated_effects",
                        "union_effects",
                    )
                    if k in sel
                }
            splits[label] = stat
        summary[split_name] = splits
    return summary


def print_table(s):
    for split, z in s.items():
        print(split, "cases", z["overall"]["cases"], flush=True)
        print(
            "method                    joint stable partial 1stjoint XY lift yaw lift70"
        )
        for key, row in z["overall"]["rows"].items():
            if key.endswith("_first") or key in (
                "anchor_blind",
                "fixed_blind",
                "anchor_score",
                "fixed_score",
                "union_blind",
                "union_score",
            ):
                continue
            stats = (
                [row[v] for v in ("joint", "stable", "partial", "first_joint")]
                + [z[l]["rows"][key]["joint"] for l in LABELS]
                + [z["lift"]["rows"][key]["height_only"]]
            )
            print(f"{key:25s}", *("%4.1f" % (v * 100) for v in stats))


def save(d, actor):
    p, y, a = verify(d, actor)
    s = tables(p, y, a)
    (d / (actor + "_summary.json")).write_text(json.dumps(s, indent=2, allow_nan=False))
    with open(d / (actor + "_summary.csv"), "w") as f:
        writer = csv.writer(f)
        writer.writerow(("split", "condition", "method", "cases") + FIELDS)
        for split, v in s.items():
            for label, z in v.items():
                for key, row in z["rows"].items():
                    writer.writerow(
                        [split, label, key, z["cases"]]
                        + [round(row[c], 6) if c in row else "" for c in FIELDS]
                    )
    print_table(s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--actor", default="wrist")
    args = ap.parse_args()
    save(args.directory, args.actor)
