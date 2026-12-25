"""Read two expected physical quantities from a fixed outcome model.

A conditional flow fits *successful* requests. Its sampled load is optimistic
when an attempt can miss. Regress delivered clearance and dual load duration
on all training outcomes, with no test-time feedback or change to ranking.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from outcomes import audit, columns, group_ids, infer, read
from trial_report import cluster, verify


def features(task, mass, events, effects):
    n = len(task)
    assert effects.shape == (n, 3, 8)
    # Invariant local movement features and predicted physical outcomes only.
    dist = np.linalg.norm(task[:, -9:-7], axis=1)
    dz = task[:, -7]
    raise_goal = dz.clip(0)
    return columns(
        dist,
        dz,
        mass,
        events,
        events * raise_goal[:, None],
        effects[:, :, 6:],
        np.linalg.norm(effects[:, :, :3], axis=2),
        np.linalg.norm(effects[:, :, 3:6], axis=2),
    )


def ridge(x, t):
    x = x.astype("d")
    mu = x.mean(0)
    std = x.std(0).clip(0.02)
    z = ((x - mu) / std).clip(-5, 5)
    bias = t.mean(0)
    w = np.linalg.solve(
        z.T @ z + np.eye(z.shape[1]) * (0.01 * len(z)), z.T @ (t - bias)
    )
    return {
        key: torch.from_numpy(v.astype("f"))
        for key, v in [("mean", mu), ("sd", std), ("weights", w), ("bias", bias)]
    }


def estimate(x, ck):
    g = lambda key: ck[key].numpy()
    z = ((x - g("mean")) / g("sd")).clip(-5, 5)
    return (z @ g("weights") + g("bias")).clip([0, 0], [1.5, 3.0]).astype("f")


def targets(y):
    # Height is the maximum over 10-tick simultaneous continuous load windows
    # of the minimum lowest-vertex rise. It does not measure final retention.
    return columns(y["requested_held_lift"], y["loaded_seconds"].clip(max=3))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train(root, actor, head):
    xs = []
    ys = []
    for group in ("factor", "support", "fresh"):
        d = root / group
        if (d / (actor + "_physics_errors.log")).stat().st_size:
            raise ValueError("Physics buffer errors in calibration")
        p, y = read(d / "pool.npz"), read(d / (actor + ".npz"))
        audit(p, y)
        assert str(y["checkpoint"]) == head["actor"] and head["profile"] == str(
            y["physics"]
        )
        ix = group_ids(p).reshape(-1)
        ix = ix[p["split"][ix] == 0]
        assert (p["host"][ix] // 5 % 5 > 1).all()
        f = infer(p, head)
        m = p.get("mass_ratio", np.ones(len(p["host"]), "f"))
        x = features(p["task"], m, f["events"], f["effects"])
        xs.append(x[ix])
        ys.append(targets(y)[ix])
    x, y = np.concatenate(xs), np.concatenate(ys)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    ck = ridge(x, y)
    ck.update(
        rows=len(y),
        events=head["events"],
        actor=head["actor"],
        profile=head["profile"],
        selector=digest(root / "refreshed/effects.pt"),
    )
    return ck


def annotate(p, model):
    if (
        tuple(p["event_names"]) != tuple(model["events"])
        or str(p["policy"]) != model["actor"]
    ):
        raise ValueError("Unexpected outcome model in support estimator")
    e = estimate(features(p["task"], p["mass_ratio"], p["events"], p["effects"]), model)
    p.update(expected_held_m=e[:, 0], expected_loaded_seconds=e[:, 1])


def score(p, y, a, ck):
    assert str(p["policy"]) == ck["actor"] and str(y["physics"]) == ck["profile"]
    assert tuple(a["events"]) == tuple(ck["events"])
    x = features(
        p["task"], p["mass_ratio"], a["predicted_events"], a["predicted_effects"]
    )
    estimate_all = estimate(x, ck)
    rows = group_ids(p)
    k = rows.shape[1] // len(a["methods"])
    start = k * list(a["methods"]).index("updated")
    ix = rows[:, start : start + k].reshape(-1)
    selected = np.repeat(a["updated_effects"], k) == p["lane"][ix]
    assert selected.sum() == len(rows)
    held = p["split"][ix] == 2
    lift = p["goal_id"][ix] == 1
    family = p["host"][ix] // 5
    assert (family[held] % 5 == 0).all()
    r = a["updated_sample"][:, 6:]
    actual = targets(y)[ix]
    results = {}
    for group, ids in [
        ("all", held),
        ("selected", held & selected),
        ("lift", held & lift),
        ("lift_selected", held & selected & lift),
    ]:
        if not ids.any():
            continue
        out = {"n": int(ids.sum())}
        for j, (name, scale) in enumerate([("held_cm", 100), ("loaded_seconds", 1)]):
            h, raw, cal = [q[ids, j] * scale for q in (actual, r, estimate_all[ix])]
            # No contact is a zero for *delivered* load, even if no contact-
            # relative displacement can be observed in the same episode.
            raw_err = np.abs(raw - h)
            err = np.abs(cal - h)
            out[name] = {
                "actual": float(h.mean()),
                "sample": float(raw.mean()),
                "expected": float(cal.mean()),
                "sample_mae": float(raw_err.mean()),
                "expected_mae": float(err.mean()),
                "delta_mae": cluster(err, raw_err, family[ids]),
            }
        results[group] = out
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--actor", required=True)
    parser.add_argument("--report", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(3)
    root = args.root
    model = root / "refreshed/effects.pt"
    file = model.with_name("support_estimate.pt")
    if not args.report:
        ck = train(
            root, args.actor, torch.load(model, map_location="cpu", weights_only=True)
        )
        torch.save(ck, file)
        print("Training rows", ck["rows"])
        return
    ck = torch.load(file, map_location="cpu", weights_only=True)
    assert digest(model) == ck["selector"]
    for cohort in args.report:
        d = root / cohort
        result = score(*verify(d, args.actor), ck)
        (d / (args.actor + "_support_estimate.json")).write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )
        print(cohort, "selected lifts", result.get("lift_selected", {}).get("n"))
        for key in ("held_cm", "loaded_seconds"):
            row = result.get("lift_selected", {}).get(key)
            if row:
                print(
                    key,
                    "actual / sampled / estimated / MAE before / after",
                    *[
                        round(row[k], 3)
                        for k in (
                            "actual",
                            "sample",
                            "expected",
                            "sample_mae",
                            "expected_mae",
                        )
                    ],
                )


if __name__ == "__main__":
    main()
