"""Recompute stricter regional contact events on all recorded, predeclared lanes.

Telemetry saves one force-filtered mean patch per finger link at 50 Hz. These
are region/contact tests, not a claim about force closure, friction or palm side.
The authoritative online hit uses float32. Saved tactile traces use float16.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def event(mask, n=3):
    return np.lib.stride_tricks.sliding_window_view(mask, n, axis=0).all(-1).any(0)


def metrics(patch, force, centers, clock, length):
    ticks = np.arange(1, len(force) + 1)[:, None]
    valid = (ticks <= length) & (ticks >= clock - 10) & (ticks <= clock + 20)
    gap = np.linalg.norm(
        patch.astype("f").reshape(len(force), len(length), 2, 6, 3)
        - centers[None, :, :, None, :],
        axis=-1,
    )
    load = force.astype("f").reshape(gap.shape)

    def pairs(radius=0.08, minimum=1.0):
        return (gap <= radius) & (load > minimum) & valid[:, :, None, None]

    def frames(radius=0.08, minimum=1.0):
        return pairs(radius, minimum).any(-1).all(-1)

    m = pairs()
    duration = frames().sum(0) / 50
    # Thumb channels T1 and T2 are not counted as two different digits.
    finger_count = m[..., :2].any(-1).astype(int) + m[..., 2:].sum(-1)
    return {
        "timed_8cm_1N": event(frames()),
        "timed_5cm_1N": event(frames(0.05)),
        "timed_3cm_1N": event(frames(0.03)),
        "timed_8cm_5N": event(frames(0.08, 5)),
        "timed_5cm_5N": event(frames(0.05, 5)),
        "timed_8cm_100ms": event(frames(), 5),
        "timed_8cm_200ms": event(frames(), 10),
        "two_digits_each": event((finger_count >= 2).all(-1)),
        "thumb_and_other_each": event(
            (m[..., :2].any(-1) & m[..., 2:].any(-1)).all(-1)
        ),
        "mean_seconds_in_window": duration,
    }


def scenes(d, actor):
    p = np.load(d / "pool.npz")
    f = np.load(d / (actor + ".trace.npz"))
    rows = f["rows"]
    if "patch" not in f:
        raise ValueError("Re-record using the force and contact patch recorder")
    if "donor" in p:
        return {
            key: np.flatnonzero(f["lane"] == i)
            for i, key in enumerate(("A", "B", "prior", "A_repeat"))
        }
    if (d / "decisions.npz").exists():
        a = np.load(d / "decisions.npz")
        variants = ("rule", "anchor_effects", "response_effects", "updated_effects")
        recorded = np.full(len(p["lane"]), -1)
        recorded[rows] = np.arange(len(rows))
        cases = np.unique(p["case"][rows])
        width = 1 + int(p["lane"].max())
        result = {key: recorded[width * cases + a[key][cases]] for key in variants}
        assert all((v >= 0).all() for v in result.values())
        return result
    return {"all": np.arange(len(rows))}


def report(d, actor):
    p = np.load(d / "pool.npz")
    y = np.load(d / (actor + ".npz"))
    f = np.load(d / (actor + ".trace.npz"))
    ids = f["rows"]
    assert not (d / (actor + "_physics_errors.log")).stat().st_size
    assert p["active"][ids].all()
    assert (p["lane"][ids] == f["lane"]).all()
    np.testing.assert_array_equal(f["length"], y["length"][ids])
    m = metrics(f["patch"], f["force"], p["center"][ids], p["clock"][ids], f["length"])
    out = {}
    for name, sel in scenes(d, actor).items():
        subset = ids[sel]
        disagreement = int((m["timed_8cm_1N"][sel] != y["contact"][subset]).sum())
        result = {
            k: float(v[sel].mean()) if v.dtype.kind == "f" else int(v[sel].sum())
            for k, v in m.items()
        }
        result.update(n=len(sel), float16_disagreements=disagreement)
        for k in (
            "contact",
            "first_region",
            "settled_request",
            "aligned",
            "joint",
            "stable",
            "end_stable",
            "supported_lift",
        ):
            if k in y:
                result[k] = int(y[k][subset].sum())
        out[name] = result
        print(
            name,
            len(sel),
            "8/5/3 cm",
            *[result[f"timed_{r}cm_1N"] for r in (8, 5, 3)],
            "200 ms",
            result["timed_8cm_200ms"],
            "replay disagreements",
            disagreement,
        )
    (d / (actor + "_contact_audit.json")).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("path", type=Path)
    a.add_argument("--actor", default="program")
    c = a.parse_args()
    report(c.path, c.actor)
