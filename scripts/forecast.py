"""Evaluate what can actually be forecast before touching the object.

Counterfactual tests keep the actor frozen. Training includes every outcome,
including failures. An auxiliary FM sample describes the successful-training
distribution. We do not substitute it for the critic's probability of success.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from outcomes import HORIZONS, audit, fit, forecast_errors, group_ids, infer, read
from scipy.spatial.transform import Rotation
from trial_report import cluster, verify


def errors(y, pred, rows, horizon):
    """Per-row error on observed events only. No filling in a censored observation."""
    assert y[f"valid_{horizon}"][rows].all()
    actual = y[f"effect_{horizon}"][rows]
    out = pred["effects"][rows, HORIZONS.index(horizon)]
    rot = (
        Rotation.from_rotvec(actual[:, 3:6]).inv() * Rotation.from_rotvec(out[:, 3:6])
    ).magnitude()
    return {
        "cm": 100 * np.linalg.norm(actual[:, :3] - out[:, :3], axis=1),
        "deg": np.rad2deg(rot),
        "height_cm": 100 * np.abs(actual[:, 6] - out[:, 6]),
        "dual": np.abs(actual[:, 7] - out[:, 7]),
    }


def physical_forecasts(y, p, preds, labels):
    rows = np.flatnonzero(p["split"] == 2)
    assert len(rows) > 0 and len(np.unique(p["host"][rows] // 5)) >= 2
    family = p["host"] // 5
    res = {
        "rows": len(rows),
        "families": len(np.unique(family[rows])),
        "observed": {str(n): int(y[f"valid_{n}"][rows].sum()) for n in HORIZONS},
    }
    preds = {**preds, "static": {"effects": np.zeros_like(preds["effects"]["effects"])}}
    res["conditional_on_contact"] = {
        k: forecast_errors(y, v, rows) for k, v in preds.items() if k != "score"
    }
    res["delta_error"] = {}
    for h in HORIZONS:
        q = rows[y[f"valid_{h}"][rows]]
        if not len(q):
            continue
        e = {k: errors(y, v, q, h) for k, v in preds.items() if k != "score"}
        res["delta_error"][str(h)] = {
            k: {key: cluster(e["effects"][key], vs[key], family[q]) for key in vs}
            for k, vs in e.items()
            if k != "effects"
        }
    res["brier"] = {}
    for name in ("joint", "stable", "supported_lift", "end_supported"):
        if name not in labels:
            continue
        q = rows if name in ("joint", "stable") else rows[y["height_task"][rows]]
        if not len(q):
            continue
        true = y[name][q].astype(float)
        scores = {
            k: v["events"][q, list(labels).index(name)]
            for k, v in preds.items()
            if "events" in v
        }
        brier = {k: (prob - true) ** 2 for k, prob in scores.items()}
        res["brier"][name] = {
            "n": len(q),
            "positive": int(true.sum()),
            "predicted": {k: float(v.mean()) for k, v in scores.items()},
            "error": {k: float(v.mean()) for k, v in brier.items()},
            "delta": {
                k: cluster(brier["effects"], v, family[q])
                for k, v in brier.items()
                if k != "effects"
            },
        }
    return res


def conditional_samples(p, y, a):
    out = {}
    # Assess R1 and R2 on ALL of their proposals under identical goals.
    width = int(p["lane"].max()) + 1
    k = width // len(a["methods"])
    for name in ("response", "updated"):
        if name + "_sample" not in a:
            continue
        j = list(a["methods"]).index(name)
        rows = (
            np.arange(len(y["joint"]))
            .reshape(-1, width)[:, j * k : (j + 1) * k]
            .reshape(-1)
        )
        ix = (p["split"][rows] == 2) & y["valid_15"][rows]
        sample = a[name + "_sample"].reshape(-1, 8)[ix]
        rows = rows[ix]
        if not len(rows):
            continue
        assert len(rows) == len(sample)
        ref = y["effect_15"][rows]
        rot = (
            Rotation.from_rotvec(ref[:, 3:6]).inv()
            * Rotation.from_rotvec(sample[:, 3:6])
        ).magnitude()
        height = y["requested_held_lift"][rows]
        dur = np.minimum(y["loaded_seconds"][rows], 3)
        out[name] = {
            "n": len(rows),
            "translation_cm": float(
                100 * np.linalg.norm(ref[:, :3] - sample[:, :3], axis=-1).mean()
            ),
            "rotation_deg": float(np.rad2deg(rot).mean()),
            "held_cm": float(100 * np.abs(height - sample[:, 6]).mean()),
            "time_s": float(np.abs(dur - sample[:, 7]).mean()),
            "predicted_height_cm": float(sample[:, 6].mean() * 100),
            "measured_height_cm": float(height.mean() * 100),
        }
    return out


def load_curve(p, y, pred, labels):
    q = np.flatnonzero((p["split"] == 2) & (p["goal_id"] == 1))
    groups = []
    for m in np.unique(p["mass_ratio"][q]):
        rows = q[p["mass_ratio"][q] == m]
        z = {"mass": float(y["mass_kg"][rows].mean()), "n": len(rows)}
        for k in ("joint", "supported_lift", "end_supported"):
            if k in labels:
                z[k] = {
                    "actual": int(y[k][rows].sum()),
                    "expected": float(
                        pred["events"][rows, list(labels).index(k)].sum()
                    ),
                }
        groups.append(z)
    return groups


def job(d, actor, groups):
    torch.set_num_threads(3)
    out = d / "forecast"
    out.mkdir(exist_ok=True)

    def get(key):
        g = d / key
        assert not (g / (actor + "_physics_errors.log")).stat().st_size
        p, y = read(g / "pool.npz"), read(g / (actor + ".npz"))
        audit(p, y)
        return p, y

    data = [get(k) for k in ("factor", "support", "fresh")]

    def load(fp):
        return torch.load(fp, map_location="cpu", weights_only=True)

    models = {
        name: load(d / "refreshed" / (name + ".pt"))
        for name in ("effects", "blind", "score")
    }
    for kind in ("nominal", "no_mode", "raw_axes"):
        f = out / (kind + ".pt")
        if not f.is_file():
            model = fit(data, kind=kind, canonical=(kind != "raw_axes"))
            torch.save(model, f)
        models[kind] = load(f)
    labels = models["effects"]["events"]
    for k in groups:
        if k == "factor":
            p, y = data[0]
            a = None
        else:
            p, y, a = verify(d / k, actor)
        for name, m in models.items():
            assert str(y["checkpoint"]) == m["actor"] and m["profile"] == str(
                y["physics"]
            )
            assert labels == m["events"]
        predictions = {name: infer(p, m) for name, m in models.items()}
        if a is not None:
            np.testing.assert_allclose(
                predictions["effects"]["events"], a["predicted_events"], atol=2e-5
            )
            np.testing.assert_allclose(
                predictions["effects"]["effects"], a["predicted_effects"], atol=2e-5
            )
        scores = physical_forecasts(y, p, predictions, labels)
        scores["load_curve"] = load_curve(p, y, predictions["effects"], labels)
        if a is not None:
            scores["fm_auxiliary"] = conditional_samples(p, y, a)
        # Control: all eight candidates really have identical context and no-mode prediction.
        cases = group_ids(p)
        assert np.max(np.ptp(predictions["no_mode"]["events"][cases], axis=1)) < 1e-5
        (out / (k + ".json")).write_text(json.dumps(scores, indent=2, allow_nan=False))
        print(k, scores["observed"], flush=True)
        for name, r in scores["conditional_on_contact"].items():
            print(
                name,
                "cm/deg at 1 s",
                *[round(r[50][m], 2) for m in ("translation_cm", "angle_deg")]
                if 50 in r
                else ["not available"],
            )
        if "supported_lift" in scores["brier"]:
            print(
                "support Brier",
                {
                    key: round(val, 4)
                    for key, val in scores["brier"]["supported_lift"]["error"].items()
                },
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--actor", default="program")
    ap.add_argument("--groups", nargs="+", default=["factor", "transfer", "oblique"])
    a = ap.parse_args()
    job(a.root, a.actor, a.groups)
