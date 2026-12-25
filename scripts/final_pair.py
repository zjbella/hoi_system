"""Pair final Teachers only, preserving all 210 IDs and per-family splits."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def compare(left, right, out, *, final=True):
    dirs = [left, right]
    init = [np.load(d / "alignment_runtime.npz", allow_pickle=False) for d in dirs]
    trace = [np.load(d / "native.trace.npz", allow_pickle=False) for d in dirs]
    if final:
        for meta, d in zip(init, dirs):
            ck = (d.parent.parent / d.name / "teacher/final.pt").resolve(strict=True)
            assert (
                ck.name == "checkpoint_final.pt"
                and ck == Path(str(meta["checkpoint"])).resolve()
            )
    for k in (
        "host",
        "clip",
        "goal",
        "onset",
        "mass",
        "inertia",
        "table_material",
        "robot_material",
        "root_v",
        "root_w",
        "joint_v",
        "obj_v",
        "obj_w",
        "tips",
        "label0",
    ):
        np.testing.assert_allclose(init[0][k], init[1][k], atol=1e-5, rtol=0)
    for k in ("goal", "clock", "host", "start_frame"):
        np.testing.assert_allclose(trace[0][k], trace[1][k], atol=1e-5, rtol=0)
    np.testing.assert_allclose(
        trace[0]["state"][0], trace[1]["state"][0], atol=1e-5, rtol=0
    )
    rows = []

    def read_csv(file):
        with file.open() as stream:
            return list(csv.DictReader(stream))

    tables = []
    for d in dirs:
        phase = read_csv(d / "phase.csv")
        load = read_csv(d / "surface.csv")
        assert len(phase) == len(load) == 210
        assert all(
            x["id"] == y["id"] == str(i) and x["goal"] == x["horizon"]
            for i, (x, y) in enumerate(zip(phase, load))
        )
        tables.append([{**x, **y} for x, y in zip(phase, load)])
    keys = (
        "timeout",
        "pose",
        "end_pose",
        "last_10_pose",
        "first_load",
        "load_type",
        "max_move_m",
        "closest_m",
        "end_m",
        "end_rad",
        "loaded",
        "qualified",
        "opposed",
        "opposed_then_move",
        "L_patch_m",
        "R_patch_m",
    )
    for a, b in zip(*tables):
        r = {
            k: a[k]
            for k in (
                "id",
                "motion",
                "split",
                "cue",
                "horizon",
                "onset",
                "event",
                "ref_opposition",
            )
        }
        assert all(b[k] == v for k, v in r.items())
        for tag, data in [("control", a), ("main", b)]:
            r.update({tag + "_" + k: data[k] for k in keys})
        rows.append(r)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "paired.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for split in ("train", "validation", "test"):
        for dual in (False, True):
            group = [
                x for x in rows if x["split"] == split and (x["cue"] == "3") == dual
            ]
            result = dict(n=len(group))
            for k in (
                "pose",
                "end_pose",
                "timeout",
                "loaded",
                "qualified",
                "opposed",
                "opposed_then_move",
            ):
                threshold = 3 if k in ("loaded", "qualified", "opposed") else 1
                a, b = [
                    np.array([int(x[tag + "_" + k]) >= threshold for x in group])
                    for tag in ("control", "main")
                ]
                result[k] = dict(
                    control=int(a.sum()),
                    main=int(b.sum()),
                    gained=int((~a & b).sum()),
                    lost=int((a & ~b).sum()),
                )
            summary[split + ("_two" if dual else "_one")] = result
    (out / "paired.json").write_text(json.dumps(summary, indent=2))
    print("Verified paired resets and physical properties for", len(rows), "clips")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["control", "main", "out"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(args.control, args.main, args.out)
