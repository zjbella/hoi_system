"""Reuse only the two demonstration lanes from support01. No generated proposals."""

import csv, json, sys
from pathlib import Path
import numpy as np


def prepare(base):
    d = base / "triples"
    d.mkdir(exist_ok=True)
    src = np.load("outputs/support01/pool.npz")
    a = np.flatnonzero(src["lane"] == 0)
    ix = np.stack((a, a + 1, a), -1).flatten()
    out = {k: src[k][ix] for k in src.files}
    out["lane"] = np.tile(np.arange(3), len(a))
    out["clock"] = np.load("outputs/reference_pairs.npz")["event"][out["host"]]
    out["film"] = out["split"] == 2
    assert out["active"].all() and (out["donor"][1::3] >= 0).all()
    for k in ("goal", "quat", "host", "clock", "frame"):
        assert np.array_equal(out[k][::3], out[k][1::3])
    for k in ("detail", "arm", "center", "path", "active"):
        assert np.array_equal(out[k][::3], out[k][2::3])
    ref = np.load(base / "alignment_runtime.npz")
    assert np.array_equal(ref["goal"][out["host"]], out["frame"])
    np.savez(d / "pool.npz", **out)
    print("Predefined A / B / A-repeat, dual cues:", len(a))


def summarize(base, stage):
    d = base / "triples"
    p = np.load(d / "pool.npz")
    v = np.load(d / (stage + ".npz"))
    trace = np.load(d / (stage + ".trace.npz"))
    teacher = np.load(base / "native.trace.npz")
    ref = np.load(base / "alignment_runtime.npz")
    host = p["host"]
    assert np.array_equal(v["host"], host) and np.array_equal(v["horizon"], p["frame"])
    np.testing.assert_allclose(
        teacher["state"][0, host], trace["state"][0], atol=0.0001
    )
    np.testing.assert_allclose(teacher["goal"][host], trace["goal"], atol=0.0001)
    np.testing.assert_allclose(ref["mass"][host].reshape(-1), v["mass_kg"], atol=1e-6)
    with np.load(d / (stage + ".physics.npz")) as sim:
        for k in (
            "inertia",
            "table_material",
            "robot_material",
            "root_v",
            "root_w",
            "joint_v",
            "obj_v",
            "obj_w",
        ):
            np.testing.assert_allclose(ref[k][host], sim[k], atol=1e-4)
    results = {}
    for group, name in enumerate(("train", "validation", "test")):
        idx = np.flatnonzero(p["split"][::3] == group) * 3
        if not len(idx):
            continue
        result = {}
        for j, lane in enumerate(("A", "B", "A_repeat")):
            rows = idx + j
            result[lane] = {
                k: int(v[k][rows].sum())
                for k in (
                    "first_region",
                    "contact",
                    "aligned",
                    "goal",
                    "joint",
                    "exclusive_joint",
                    "settled_joint",
                    "aligned_end",
                    "fall",
                )
            }
            result[lane].update(
                {k: float(np.median(v[k][rows])) for k in ("min_m", "end_m")}
            )
        result["n"] = len(idx)
        result["both_exclusive_joint"] = int(
            (v["exclusive_joint"][idx] & v["exclusive_joint"][idx + 1]).sum()
        )
        result["repeat_joint_disagreement"] = int(
            (v["joint"][idx] != v["joint"][idx + 2]).sum()
        )
        results[name] = result
    (d / (stage + ".json")).write_text(json.dumps(results, indent=2))
    print(stage, results.get("test"))
    with (d / (stage + ".csv")).open("w") as f:
        cols = [k for k in v.files if v[k].shape == host.shape]
        w = csv.writer(f)
        w.writerow(["split", "donor", *cols])
        for i in range(len(host)):
            w.writerow([p["split"][i], p["donor"][i], *[v[k][i] for k in cols]])


if __name__ == "__main__":
    tag, stage = sys.argv[1:]
    folder = Path("outputs/eval") / tag
    if stage == "build":
        prepare(folder)
    else:
        summarize(folder, stage)
