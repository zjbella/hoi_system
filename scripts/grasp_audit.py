"""Analyze five-box grasp geometry and actual load from native Teacher traces.

This is a diagnostic, not a requirement that every action be a pinch.
Kinematics are checked against the recorded reference body origins. No physical
force is inferred from kinematics: label synchrony (reference) and measured
force synchrony (Isaac) are reported in different columns.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import trimesh
import yaml
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/hoi1"))
from opposition import surface
from restarts import PROBES

NAMES = [
    side + "_" + digit
    for side in ("L", "R")
    for digit in (
        "thumb_intermediate",
        "thumb_distal",
        "index_intermediate",
        "middle_intermediate",
        "ring_intermediate",
        "pinky_intermediate",
    )
]


def local(points, state):
    q = state[:, [64, 65, 66, 63]]
    r = Rotation.from_quat(q).as_matrix()
    return ((points - state[:, None, 60:63]) @ r).astype("f").reshape(-1, 2, 6, 3)


def features(links, sensor, boxes):
    gap, n = surface(torch.from_numpy(links), boxes)
    gap, n = gap.numpy(), n.numpy()
    # 2 thumb links x 4 opposing finger links. Do not pick a named point.
    a = n[:, :, :2, None]
    b = n[:, :, None, 2:]
    against = (a * b).sum(-1) < -0.3
    near = np.abs(gap) < 0.045
    pair = near[:, :, :2, None] & near[:, :, None, 2:] & against
    both = sensor[:, :, :2, None] & sensor[:, :, None, 2:]

    def any_pair(m):
        return m.any(axis=(-2, -1))

    return {
        "active": sensor.any(-1),
        "thumb": sensor[:, :, :2].any(-1),
        "digit": sensor[:, :, 2:].any(-1),
        "together": any_pair(both),
        "opposed": any_pair(pair),
        "pinch": any_pair(pair & both),
        "flat": (sensor & (n[..., 2] > 0.7)).any(-1)
        & ~(sensor & (n[..., 2] < -0.3)).any(-1),
    }


def longest(mask):
    a = np.diff(np.r_[0, mask.astype(int), 0])
    return int(np.max(np.flatnonzero(a == -1) - np.flatnonzero(a == 1), initial=0))


def read(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def load():
    assets = Path("data/objects/smalltable/smalltable.obj")
    mesh = trimesh.load(assets, force="mesh")
    boxes = torch.from_numpy(
        np.stack([p.bounds for p in mesh.split(only_watertight=False)]).astype("f")
    )
    assert len(boxes) == 5
    cfg = yaml.safe_load(Path("data/meta.yaml").read_text())
    ids = [cfg["body_names"].index(n) for n in NAMES]
    raw = read("data/smalltable_42clip_var5.npz")
    pairs = read("outputs/reference_pairs.npz")
    assert int(raw["fps"][0]) == 50
    starts = np.cumsum(raw["motion_lengths"]) - raw["motion_lengths"]
    ref = np.column_stack(
        (
            raw["body_pos_w"][:, 0],
            raw["body_quat_w"][:, 0],
            raw["joint_pos"],
            raw["object_pos_w"],
            raw["object_quat_w"],
        )
    )
    model = mj.MjModel.from_xml_path(
        str(next((Path(__file__).resolve().parents[1] / "genrl/assets/unitree_g1").resolve().glob("*.xml")))
    )
    data = mj.MjData(model)
    jids = [model.joint(k).qposadr[0] for k in cfg["joint_names"]]
    bids = [model.body(k).id for k in NAMES]

    wrists = [model.body(side + "_wrist_yaw_link").id for side in ("left", "right")]

    def fk(states, with_wrist=False):
        if with_wrist:
            origin = np.empty((len(states), 2, 3), "f")
            frame = np.empty((len(states), 2, 3, 3), "f")
        pts = np.empty((len(states), len(bids), 3), "f")
        for i, v in enumerate(states):
            data.qpos[:7] = v[:7]
            data.qpos[jids] = v[7:60]
            mj.mj_kinematics(model, data)
            pts[i] = data.xpos[bids]
            if with_wrist:
                origin[i] = data.xpos[wrists]
                frame[i] = data.xmat[wrists].reshape(2, 3, 3)
        return (pts, origin, frame) if with_wrist else pts

    landmarks = raw["body_pos_w"][:, ids]
    sample = np.arange(0, len(ref), 47)
    err = np.linalg.norm(fk(ref[sample]) - landmarks[sample], axis=-1)
    print("FK/reference median,p95,max cm", 100 * np.quantile(err, [0.5, 0.95, 1]))
    if np.quantile(err, 0.95) > 0.015:
        raise ValueError("Re-rendering model and reference links do not agree.")
    return (
        cfg,
        ref,
        starts,
        raw["motion_lengths"],
        pairs,
        landmarks,
        raw["contact_label"][:, ids] > 0,
        boxes,
        fk,
    )


def evaluate(folder, env):
    cfg, ref, starts, lengths, pairs, landmarks, labels, boxes, fk = env
    z = read(folder / "native.trace.npz")
    e = read(folder / "first.npz")
    assert z["names"].tolist() == cfg["joint_names"]
    assert np.array_equal(z["host"], e["host"])
    rows = []
    for i, h in enumerate(z["host"]):
        probe_run = len(z["host"]) > len(starts)
        lane = PROBES[i % len(PROBES)] if probe_run else "origin"
        offset = int(z["start_frame"][i]) if "start_frame" in z else 0
        start = starts[h] + offset
        t = int(z["clock"][i])
        end = min(t + 60, int(lengths[h]) - 1 - offset, int(e["limit"][i]))
        lo = max(t - 10, 1)
        # Use the same full diagnostic window for every policy. Early deaths
        # are failures and cannot improve the score by shortening the window.
        frame = np.arange(lo, end + 1)
        if not len(frame):
            raise ValueError((h, t, end))
        valid = frame <= z["length"][i]
        sel = frame[valid]
        assert np.linalg.norm(ref[start, :3] - z["state"][0, i, :3]) < 1e-4
        demo = ref[start + frame]
        p = local(landmarks[start + frame], demo)
        lab = labels[start + frame].reshape(-1, 2, 6)
        sim = z["state"][sel, i]
        w = np.zeros_like(p)
        if len(sel):
            w[valid] = local(fk(sim), sim)
        forces = np.zeros(lab.shape, "f")
        forces[valid] = z["force"][sel - 1, i].reshape(-1, 2, 6)
        active = pairs["active"][h].astype(bool)
        measured = features(w, forces > 1.0, boxes)
        reference = features(p, lab, boxes)
        row = {
            "host": int(h),
            "lane": lane,
            "offset": offset,
            "hands": int(active.sum()),
            "held": bool(pairs["held"][h]),
            "ticks": len(frame),
            "observed": len(sel),
        }
        for key in ("success", "timeout", "goal", "pos", "move", "loaded_motion"):
            row[key] = bool(e[key][i])
        for prefix, item in (("demo", reference), ("actor", measured)):
            for k, m in item.items():
                present = m[:, active].all(-1)
                if prefix == "actor":
                    present &= valid
                row[prefix + "_" + k] = longest(present)
        track = lab & active[None, :, None] & valid[:, None, None]
        err = np.linalg.norm(w - p, axis=-1)
        row["contact_link_cm"] = (
            float(np.median(err[track]) * 100) if track.any() else None
        )
        row["hand_cm"] = (
            float(np.median(err[valid][:, active]) * 100) if valid.any() else None
        )
        row["reference_supported"] = int((lab.any(-1)[:, active].all(-1)).sum())
        rows.append(row)
    result = {}
    groups = (
        ("single", [r for r in rows if r["hands"] == 1]),
        ("dual", [r for r in rows if r["hands"] == 2]),
        ("held_single", [r for r in rows if r["hands"] == 1 and r["held"]]),
        ("held_dual", [r for r in rows if r["hands"] == 2 and r["held"]]),
    )
    if probe_run:
        groups = [
            (label + "_" + name, [r for r in sample if r["lane"] == label])
            for label in PROBES
            for name, sample in groups
        ]
    for name, group in groups:
        if not group:
            continue
        summary = {}
        for pref in ("demo", "actor"):
            for key in (
                "active",
                "thumb",
                "digit",
                "together",
                "opposed",
                "pinch",
                "flat",
            ):
                k = pref + "_" + key
                summary[k] = sum(r[k] >= 3 for r in group)
        for name2, key in (
            ("opposed", "opposed"),
            ("pinch", "pinch"),
            ("touch", "active"),
        ):
            ref_rows = [r for r in group if r["demo_" + key] >= 3]
            summary["recovered_" + name2] = sum(
                r["actor_" + key] >= 3 for r in ref_rows
            )
            summary["recovered_" + name2 + "_and_moved"] = sum(
                r["actor_" + key] >= 3 and r["move"] for r in ref_rows
            )
        for key in ("contact_link_cm", "hand_cm"):
            data = [r[key] for r in group if r[key] is not None]
            summary[key] = float(np.median(data)) if data else None
        summary["n"] = len(group)
        summary["has_window"] = sum(r["observed"] > 0 for r in group)
        summary["move"] = sum(r["move"] for r in group)
        summary["goal"] = sum(r["goal"] for r in group)
        result[name] = summary
        print(
            folder.name,
            name,
            *(
                str(k) + "=" + str(summary[k])
                for k in (
                    "n",
                    "move",
                    "goal",
                    "demo_opposed",
                    "recovered_opposed",
                    "demo_pinch",
                    "recovered_pinch",
                    "contact_link_cm",
                )
            ),
        )
    (folder / "grip.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    with (folder / "grip.csv").open("w") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("directory", type=Path, nargs="+")
    args = a.parse_args()
    torch.set_num_threads(1)
    env = load()
    for directory in args.directory:
        evaluate(directory, env)
