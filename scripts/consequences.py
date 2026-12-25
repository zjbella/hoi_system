"""Are a generator's motion and proposed consequences coupled?

The response flow fits successful commands. Its sampled effect is a hypothesis,
not an unbiased forecast. Compare to the other seven predictions at the same
task, to the motion's last knot, and to the outcome model (trained with failures).
No generated value is used as a target. No changes to precommitted choices.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from trial_report import cluster, verify


def errors(pred, actual):
    """Row-aligned distances, including the SO(3) geodesic near the branch cut."""
    assert pred.shape == actual.shape and pred.shape[1] >= 6
    a, b = (Rotation.from_rotvec(q[:, 3:6]) for q in (pred, actual))
    d = {
        "translation_cm": 100 * np.linalg.norm(pred[:, :3] - actual[:, :3], axis=1),
        "rotation_deg": np.rad2deg((a.inv() * b).magnitude()),
    }
    if pred.shape[1] == 8:
        d.update(
            held_cm=100 * np.abs(pred[:, 6] - actual[:, 6]),
            loaded_seconds=np.abs(pred[:, 7] - actual[:, 7]),
        )
    return d


def pairing(pred, actual, keep, families, k):
    """Average all k−1 mismatches. Censored outcomes have zero comparison weight.

    Other samples are drawn from the whole proposed set. Do not condition a
    control's eligibility on that control's *own* physical outcome.
    """
    assert pred.shape == actual.shape and k > 1 and len(pred) % k == 0
    assert len(families) == len(keep) == len(pred)
    if not keep.any():
        return {}
    x = pred.reshape(-1, k, pred.shape[-1])
    real = actual[keep]
    match = errors(pred[keep], real)
    perm = [
        errors(np.roll(x, i, axis=1).reshape(pred.shape)[keep], real)
        for i in range(1, k)
    ]
    return {
        key: {
            "error": float(value.mean()),
            "other": float(np.mean([z[key] for z in perm])),
            "other_minus_own": cluster(
                np.mean([z[key] for z in perm], axis=0), value, families[keep]
            ),
        }
        for key, value in match.items()
    }


def method(p, y, a, name):
    names = list(a["methods"])
    n = len(a["rule"])
    k = len(p["lane"]) // (n * len(names))
    assert n * k * len(names) == len(p["lane"]) and k == 8
    rows = np.arange(len(p["lane"])).reshape(n, len(names), k)[:, names.index(name)]
    assert (p["case"][rows] == np.arange(n)[:, None]).all()
    assert (p["mode_id"][rows] == np.arange(k)).all()
    idx = rows.reshape(-1)
    raw = a[name + "_sample"]
    assert raw.shape == (n * k, 8) and np.isfinite(raw).all()
    family = p["host"][idx] // 5
    test = p["split"][idx] == 2
    observed = y["valid_15"][idx]
    assert (family[test] % 5 == 0).all() and test.any()
    measured = np.column_stack(
        (
            y["effect_15"][idx, :6],
            y["requested_held_lift"][idx],
            y["loaded_seconds"][idx].clip(max=3),
        )
    )
    selected = p["lane"][idx] == np.repeat(a[name + "_effects"], k)
    assert selected.reshape(n, k).sum(1).min() == 1 and selected.sum() == n
    rank = a["predicted_effects"][idx, 0, :6]

    def evaluate(mask):
        ii = test & mask
        good = ii & observed
        r = {"trials": int(ii.sum()), "observed": int(good.sum())}
        if not ii.any():
            return r
        if good.any():
            r["paired"] = pairing(raw, measured, good, family, k)
            r["scorer"] = pairing(rank, measured[:, :6], good, family, k)
            r["static"] = {
                key: float(v.mean())
                for key, v in errors(
                    np.zeros_like(rank[good]), measured[good, :6]
                ).items()
            }
        # Zero *achieved* support and duration without confirmed contact are
        # well-defined, unlike motion at an undefined event time.
        for j, key, scale in [(6, "support_cm", 100), (7, "load_s", 1)]:
            pred = scale * raw[ii, j]
            actual = scale * measured[ii, j]
            r[key] = {
                "hypothesis": float(pred.mean()),
                "achieved": float(actual.mean()),
                "mae": float(np.abs(pred - actual).mean()),
                "bias": cluster(pred, actual, family[ii]),
            }
        return r

    return {
        "all": evaluate(test),
        "chosen": evaluate(selected),
        "lift": evaluate(p["goal_id"][idx] == 1),
        "lift_chosen": evaluate((p["goal_id"][idx] == 1) & selected),
    }


def report(d, actor):
    p, y, a = verify(d, actor)
    out = {
        name: method(p, y, a, name)
        for name in ("response", "updated")
        if name + "_sample" in a
    }
    for name, r in out.items():
        v = r["all"]
        lift = r["lift_chosen"].get("support_cm", {})
        print(d.name, name, v["observed"], "/", v["trials"], end=" ")
        for src in ("paired", "scorer"):
            for key in ["translation_cm", "rotation_deg"]:
                e = v.get(src, {}).get(key, {})
                if e:
                    print(
                        f"{src} {key} {e['error']:.2f} other {e['other']:.2f}", end=" "
                    )
        if lift:
            print(
                "lift target vs held",
                round(lift["hypothesis"], 1),
                round(lift["achieved"], 1),
                end=" ",
            )
        print()
    (d / (actor + "_consequences.json")).write_text(
        json.dumps(out, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--actor", required=True)
    args = ap.parse_args()
    report(args.directory, args.actor)
