"""Audit duration at the requested hand and export consecutive single-hand replays."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def measure(d):
    import trimesh

    mesh = trimesh.load("data/objects/smalltable/smalltable.obj", force="mesh")
    plate = max(
        mesh.split(only_watertight=False), key=lambda m: m.extents[0] * m.extents[1]
    )
    lo, hi = plate.bounds
    tape = dict(np.load(d / "native.trace.npz"))
    with open(d / "thumb.csv") as f:
        rows = [r for r in csv.DictReader(f) if int(r["reference_up"])]
    longest = []
    for row in rows:
        i = int(row["host"])
        s = 6 * int(row["hand"] == "R")
        t = int(row["event"]) - 1
        index = slice(t, min(tape["length"][i], t + 75))
        z = tape["patch"][index, i, s : s + 6, 2]
        use = tape["force"][index, i, s : s + 6] > 1
        both = (use[:, :2] & (abs(z[:, :2] - hi[2]) <= 0.008)).any(1) & (
            use[:, 2:] & (abs(z[:, 2:] - lo[2]) <= 0.008)
        ).any(1)
        longest.append(
            int((np.diff(np.flatnonzero(~np.r_[False, both, False])) - 1).max())
        )
    a = np.array(longest)
    out = dict(
        n=len(rows),
        median_seconds=float(np.median(a) * 0.02),
        at_least_200ms=int((a >= 10).sum()),
        at_least_500ms=int((a >= 25).sum()),
        at_least_1s=int((a >= 50).sum()),
    )
    (d / "duration.json").write_text(json.dumps(out, indent=2))
    print(d, out)
    return tape, np.array([int(r["host"]) for r in rows])


def extract(d):
    base, ids = measure(Path("outputs/eval/distill28_final"))
    grip, ix = measure(d)
    np.testing.assert_array_equal(ids, ix)
    for k in ("goal", "clock", "names"):
        np.testing.assert_allclose(
            base[k], grip[k], atol=1e-4
        ) if k != "names" else np.testing.assert_array_equal(base[k], grip[k])
    np.testing.assert_allclose(base["state"][0], grip["state"][0], atol=1e-4)
    ids = ids[:3]
    out = dict(
        ids=ids, goal=grip["goal"][ids], clock=grip["clock"][ids], names=grip["names"]
    )
    for i, t in enumerate([base, grip]):
        out[f"state{i}"] = t["state"][:, ids]
        out[f"length{i}"] = t["length"][ids]
    np.savez_compressed(d / "grip.npz", **out)


def render(path):
    import film as f

    z = np.load(path)
    np.testing.assert_array_equal(z["names"], f.joint_names)
    cases = []
    for j, i in enumerate(z["ids"]):
        scenes = [(f.reference(i, 500), z["goal"][j])]
        for k in range(2):
            scenes.append((z[f"state{k}"][: z[f"length{k}"][j] + 1, j], z["goal"][j]))
        np.testing.assert_allclose(scenes[0][0][0], scenes[1][0][0], atol=1e-4)
        cases.append(
            (
                j,
                ["Reference", "Teacher 1600", "Grip " + path.stem],
                scenes,
                int(z["clock"][j]),
                "Single hand at onset",
            )
        )
    f.render(
        path.with_suffix(".mp4"),
        cases,
        step=5,
        show_goal=True,
        scene_name=lambda j: f"G1   /   rollout {z['ids'][j]}",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    path = ap.parse_args().path
    extract(path) if path.is_dir() else render(path)
