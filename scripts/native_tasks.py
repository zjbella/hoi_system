"""Decompose full-start Teacher outcomes by measured motion and target type.

"Single" identifies the cue only. The demonstration may require a second
hand later. All metrics stop at the first termination. Never force yaw
symmetry, a particular contact surface or a single final grasp style.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from effects import clearance, mesh_corners, rotate, streak


def demonstration(host, limit):
    raw = np.load("data/smalltable_42clip_var5.npz")
    names = yaml.safe_load(Path("data/meta.yaml").read_text())["body_names"]
    links = [
        names.index(side + "_" + link)
        for side in ("L", "R")
        for link in (
            "thumb_intermediate",
            "thumb_distal",
            "index_intermediate",
            "middle_intermediate",
            "ring_intermediate",
            "pinky_intermediate",
        )
    ]
    sizes = raw["motion_lengths"]
    first = np.cumsum(sizes) - sizes
    end = first[host] + limit
    assert (limit <= sizes[host]).all() and raw["fps"][0] == 50
    lab = (raw["contact_label"][:, links].reshape(-1, 2, 6) > 0).any(-1)
    both = lab.all(-1)

    def paired(a, b):
        # A reference to contact in both hands for 5 consecutive ticks (0.1 s).
        return bool(
            np.any(np.convolve(both[a:b].astype(int), np.ones(5), "valid") >= 5)
        )

    count = np.array([paired(a, b) for a, b in zip(first[host], end)])
    complete = np.array([paired(a, a + n) for a, n in zip(first[host], sizes[host])])
    pose = np.c_[raw["object_pos_w"][end - 1], raw["object_quat_w"][end - 1]]
    return count, complete, pose, raw["object_pos_w"][first[host]]


def native(folder):
    z = np.load(folder / "native.trace.npz")
    e = np.load(folder / "first.npz")
    host = z["host"]
    assert (
        len(set(host)) == len(host)
        and (z.get("start_frame", np.zeros_like(host)) == 0).all()
    ), "native starts only"
    assert (host == e["host"]).all() and (z["length"] == e["length"]).all()
    a = np.load("outputs/reference_pairs.npz")
    active = a["active"][host]
    dual = active.all(-1)
    frame_file = folder / "alignment_runtime.npz"
    counts = np.load(frame_file)["goal"] + 1 if frame_file.exists() else e["limit"]
    paired, full, expected, initial = demonstration(host, counts)
    assert np.allclose(z["state"][0, :, 60:63], initial, atol=1e-4)
    assert np.allclose(z["goal"][:, :3], expected[:, :3], atol=1e-4)
    assert (((z["goal"][:, 3:] * expected[:, 3:]).sum(-1)) ** 2 > 0.9999).all()
    start = torch.tensor(z["state"][0, :, -7:])
    state = torch.tensor(z["state"][1:, :, -7:])
    goal = torch.tensor(z["goal"])
    force = torch.tensor(z["force"]).reshape(*state.shape[:2], 2, 6).amax(-1) > 1
    length = torch.tensor(z["length"]).long()
    end = (length - 1, torch.arange(len(host)))
    live = torch.arange(len(state))[:, None] < length
    dist = (state[..., :3] - goal[:, :3]).norm(dim=-1).masked_fill(~live, float("inf"))
    turn = 2 * (state[..., 3:] * goal[:, 3:]).sum(-1).abs().clamp(max=1).acos()
    pos = (dist <= 0.15).any(0)
    reached = ((dist <= 0.15) & (turn <= 0.4)).any(0)
    assert np.array_equal(pos.numpy(), e["pos"]) and np.array_equal(
        reached.numpy(), e["goal"]
    )

    def up(x):
        return rotate(x[..., 3:], x.new_tensor([0.0, 0.0, 1.0]).expand_as(x[..., 4:]))

    v = torch.as_tensor(mesh_corners())
    floor = clearance(start, v)
    want = clearance(goal, v) - floor
    h = clearance(state, v) - floor
    tilt = (up(state) * up(goal)).sum(-1).clamp(-1, 1).acos()
    changed_tilt = (up(goal) * up(start)).sum(-1).clamp(-1, 1).acos()
    lift = want >= 0.12
    inverted = lift & (changed_tilt > np.pi / 2)
    label = np.select(
        [inverted, lift, changed_tilt >= 0.3], ["inverted_lift", "lift", "tilt"], "low"
    )
    # No requirement to use the original surface. Require a minimum fraction
    # of 2-hand force ticks to avoid calling thrown objects supported.
    dual_force = force.all(-1) & live
    load = torch.nn.functional.pad(dual_force.int().cumsum(0), (0, 0, 1, 0))
    at_least_eight = torch.nn.functional.pad(load[10:] - load[:-10], (0, 0, 9, 0)) >= 8
    raised = streak((h >= 0.7 * want) & live & lift, 10)
    supported = (
        streak((h >= 0.7 * want) & live & lift & (tilt < 0.7), 10) & at_least_eight
    )
    closest = (dist.argmin(0), end[1])
    data = {
        "host": host,
        "kind": label,
        "held": a["held"][host],
        "dual": dual,
        "ref_both": paired,
        "ref_full_both": full,
        "duration": e["success"],
        "timeout": e["timeout"],
        "move20": e["move"],
        "pos15": pos,
        "pose15": reached,
        "pose_at_end": (dist[end] <= 0.15) & (turn[end] <= 0.4),
        "physical_both": streak(dual_force, 5).any(0),
        "lift": lift,
        "raised": raised.any(0),
        "supported": supported.any(0),
        "target_clearance": want,
        "peak_clearance": h.masked_fill(~live, -float("inf")).amax(0),
        "min_m": dist[closest],
        "end_m": dist[end],
        "angle_at_closest": turn[closest],
        "closest_s": (closest[0] + 1) * 0.02,
    }
    data = {k: np.asarray(x).tolist() for k, x in data.items()}
    with open(folder / "native_tasks.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(data.keys())
        w.writerows(zip(*data.values()))
    groups = dict(
        all=np.ones(len(host), bool),
        single=~dual,
        dual=dual,
        **{k: label == k for k in sorted(set(label))},
    )
    for key in list(groups):
        groups[key + "_held"] = groups[key] & a["held"][host]
    report = {}
    for k, m in groups.items():
        if not m.any():
            continue
        report[k] = {"n": int(m.sum())}
        for j, val in data.items():
            col = np.asarray(val)[m]
            if col.dtype.kind == "b":
                report[k][j] = int(col.sum())
            elif col.dtype.kind == "f":
                report[k]["median_" + j] = round(float(np.median(col)), 4)
    (folder / "native_tasks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(folder, "n timeout moved20 pos15 pose15 raise70 support70 median_min_m")
    for key, rec in report.items():
        if key.endswith("held") and key != "all_held":
            continue
        print(
            key,
            *[
                rec[k]
                for k in (
                    "n",
                    "timeout",
                    "move20",
                    "pos15",
                    "pose15",
                    "raised",
                    "supported",
                    "median_min_m",
                )
            ],
        )
    print(
        "Single cue but >=0.1s simultaneous reference hands to goal / to end",
        report.get("single", {}).get("ref_both"),
        report.get("single", {}).get("ref_full_both"),
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("dirs", type=Path, nargs="+")
    torch.set_num_threads(2)
    for root in args.parse_args().dirs:
        native(root)
