"""Resolve object-tracking failure in the active hand, with one row per replay.

All arrays use wxyz. Compare world and local landmarks to each policy's own
archive. Re-anchor the same physical hand kinematically to the reference root
or wrist. These are geometric diagnostics, not additional physics rollouts.
"""

import csv
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from grasp_audit import load, longest, NAMES
from opposition import surface, loaded_surface

BASE = Path("outputs/dec26/work")
ROOT = Path("outputs/eval")


def rot(q):
    return Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()


def coords(p, x):
    return (p - x[:, None, :3]) @ rot(x[:, 3:7])


def cm(a, b):
    return float(np.linalg.norm(a - b, axis=-1).mean() * 100)


def read(key, ref, order, source):
    if key.startswith("d4"):
        f = np.load(BASE / (key + ".json.trace.npz"))
        h = f["source_id"]
        ix = [list(f["tips"]).index(name) for name in NAMES]
        jx = [list(f["names"]).index(name) for name in order]
        s = f["state"].copy()
        s[:, :, 7:60] = s[:, :, np.array(jx) + 7]
        patch = f["patch"][:, :, ix]
        patch[~f["valid"][:, :, ix]] = np.nan
        a = np.load(Path("../weave24/newrl") / str(f["dataset"]))
        assert np.array_equal(
            np.char.replace(a["motion_names"].astype(str), "__policy_rollout", ""),
            source["motion_names"][h],
        )
        return h, s, f["steps"], f["force"][:, :, ix], patch, a, f["goal"], f["common"]
    d = ROOT / key
    f = np.load(d / "native.trace.npz")
    assert list(f["names"]) == list(order)
    schedule = np.load(d / "alignment_runtime.npz")
    if "source_ids" in schedule and len(f["host"]) == 209:
        h = schedule["source_ids"]
        data = np.load("../weave24/newrl/data/weave/smalltable_rollout.npz")
        assert np.array_equal(
            np.char.replace(data["motion_names"].astype(str), "__policy_rollout", ""),
            source["motion_names"][h],
        )
        starts = np.cumsum(source["motion_lengths"]) - source["motion_lengths"]
        common = ref[starts[h] + schedule["goal"], 60:67]
        return (
            h,
            f["state"],
            f["length"],
            f["force"],
            f["patch"],
            data,
            f["goal"],
            common,
        )
    return (
        f["host"],
        f["state"],
        f["length"],
        f["force"],
        f["patch"],
        source,
        f["goal"],
        f["goal"],
    )


def targets(v, g):
    dist = np.linalg.norm(v[:, 60:63] - g[:3], axis=-1)
    angle = 2 * np.arccos(np.clip(np.abs(v[:, 63:67] @ g[3:]), 0, 1))
    return (dist <= 0.15) & (angle <= 0.4)


def diagnostic(key, env):
    cfg, ref, starts, lens, pair, _, _, boxes, fk = env
    source = np.load("data/smalltable_42clip_var5.npz")
    hosts, states, length, force, patch, a, goals, common = read(
        key, ref, cfg["joint_names"], source
    )
    offsets = np.cumsum(a["motion_lengths"]) - a["motion_lengths"]
    tip_id = [cfg["body_names"].index(k) for k in NAMES]
    pos = a["body_pos_w"]
    q = a["body_quat_w"]
    target = np.column_stack(
        [pos[:, 0], q[:, 0], a["joint_pos"], a["object_pos_w"], a["object_quat_w"]]
    )
    labels = a["contact_label"][:, tip_id] > 0
    rows = []
    for i, host in enumerate(hosts):
        if pair["active"][host].sum() != 1:
            continue
        start = offsets[i]
        end = start + a["motion_lengths"][i]
        side = int(pair["active"][host].argmax())
        f = slice(6 * side, 6 * side + 6)
        expected = labels[start:end, f].any(1)
        onset = (
            int(np.flatnonzero(expected)[0])
            if expected.any()
            else int(pair["event"][host])
        )
        t = int(length[i])
        s = states[: t + 1, i]
        ref_s = target[start : start + t + 1]
        assert np.max(np.abs(s[0, :3] - ref_s[0, :3])) < 1.0e-4
        links, wr, wa = fk(s, True)
        tg, wg, wb = fk(ref_s, True)
        m = links[:, f]
        r = tg[:, f]
        w = wr[:, side]
        v = wg[:, side]
        local = coords(m, s[:, 60:])
        desired = coords(r, ref_s[:, 60:])
        row = dict(
            id=int(host),
            method=key,
            name=source["motion_names"][host],
            end=t,
            onset=onset,
            cue=int(pair["event"][host]),
            own_cue=bool(expected[pair["event"][host]]),
            pure=bool(not labels[start:end].reshape(-1, 2, 6)[:, 1 - side].any()),
            ref_fk_cm=cm(tg, pos[start : start + t + 1, tip_id]),
            target_hit=int(targets(s, goals[i]).any()),
            common_hit=int(targets(s, common[i]).any()),
            goal_end=int(targets(s, goals[i])[-1]),
            move20=int(
                np.linalg.norm(s[:, 60:63] - s[0, 60:63], axis=-1).max() >= 0.20
            ),
        )
        for label, k in [
            ("before", onset - 10),
            ("touch", onset),
            ("after", onset + 10),
            ("cue", row["cue"]),
        ]:
            values = {}
            if 0 <= k <= t:
                sl = slice(k, k + 1)
                values = dict(
                    root=cm(s[k, :3], ref_s[k, :3]),
                    obj=cm(s[k, 60:63], ref_s[k, 60:63]),
                    wrist=cm(w[k], v[k]),
                    hand=cm(m[k], r[k]),
                    relative=cm(local[k], desired[k]),
                    root_aligned=cm(coords(m[sl], s[sl]), coords(r[sl], ref_s[sl])),
                    wrist_centered=cm(m[k] - w[k], r[k] - v[k]),
                    hand_shape=cm(
                        (m[k] - w[k]) @ wa[k, side], (r[k] - v[k]) @ wb[k, side]
                    ),
                    wrist_deg=float(
                        np.degrees(
                            Rotation.from_matrix(
                                wa[k, side].T @ wb[k, side]
                            ).magnitude()
                        )
                    ),
                    wrist_relative=cm(
                        coords(w[sl, None], s[sl, 60:]),
                        coords(v[sl, None], ref_s[sl, 60:]),
                    ),
                    root_relative=cm(
                        coords(s[sl, None, :3], s[sl, 60:]),
                        coords(ref_s[sl, None, :3], ref_s[sl, 60:]),
                    ),
                )
            for name, x in values.items():
                row[label + "_" + name] = round(x, 3)
        # Three force checks share the same onset-relative window. No predicted
        # contact probabilities or reference positives enter measured opposition.
        lo = max(onset - 10, 1)
        hi = min(int(pair["event"][host]) + 60, t)
        z = patch[lo - 1 : hi, i, f]
        load1 = force[lo - 1 : hi, i, f] > 1
        valid = load1 & np.isfinite(z).all(-1)
        gap, normal = surface(
            torch.tensor(np.nan_to_num(z), dtype=torch.float32), boxes
        )
        norm = normal.numpy()
        ok = valid & (gap.abs().numpy() <= 0.012)
        angle = (norm[:, :2, None] * norm[:, None, 2:]).sum(-1)
        opposed = (ok[:, :2, None] & ok[:, None, 2:] & (angle < -0.3)).any((1, 2))
        two = load1[:, :2].any(-1) & load1[:, 2:].any(-1)
        low = (valid & (z[..., 2] < -0.010)).any(-1)
        # Compare to the actual indicated links and their estimated surface normals.
        # Count reference opportunities over the full target window, even after a fall.
        ref_end = min(int(pair["event"][host]) + 60, int(a["motion_lengths"][i]) - 1)
        ix = slice(start + lo, start + ref_end + 1)
        desired_links = coords(pos[ix, :][:, tip_id], target[ix, 60:]).reshape(
            -1, 2, 6, 3
        )
        lab = labels[ix].reshape(-1, 2, 6)
        measured = torch.zeros(lab.shape)
        points = torch.full((*lab.shape, 3), float("nan"))
        if len(z):
            measured[: len(z)] = torch.as_tensor(force[lo - 1 : hi, i]).reshape(
                -1, 2, 6
            )
            points[: len(z)] = torch.as_tensor(patch[lo - 1 : hi, i]).reshape(
                -1, 2, 6, 3
            )
        _, _, want, approved = loaded_surface(
            torch.as_tensor(desired_links),
            torch.tensor(lab),
            measured,
            points,
            boxes,
            audit=True,
        )
        row.update(
            ref_opposition=longest(want[:, side].numpy()),
            matched_opposition=longest(approved[:, side].numpy()),
            low=longest(low),
            together=longest(two),
            opposed=longest(opposed),
            loaded=longest(load1.any(-1)),
        )
        ok3 = (
            np.convolve(opposed.astype(int), np.ones(3), mode="full")[: len(z)] >= 3
            if len(z)
            else []
        )
        at = lo + int(np.argmax(ok3)) if np.any(ok3) else len(s)
        row.update(
            pinch_goal=int(targets(s[at:], goals[i]).any()),
            pinch_common=int(targets(s[at:], common[i]).any()),
        )
        rows.append(row)
    print(key, len(rows), flush=True)
    return rows


def summary(rr):
    x = dict(n=len(rr))
    for k in (
        "loaded",
        "together",
        "opposed",
        "low",
        "ref_opposition",
        "matched_opposition",
    ):
        x[k] = sum(r[k] >= 3 for r in rr)
    for k in (
        "move20",
        "target_hit",
        "common_hit",
        "goal_end",
        "pinch_goal",
        "pinch_common",
        "own_cue",
    ):
        x[k] = sum(r[k] for r in rr)
    for k in sorted(set().union(*(r.keys() for r in rr))):
        if k.startswith(("touch_", "before_", "after_", "cue_", "ref_fk")):
            values = [r[k] for r in rr if k in r]
            x[k] = round(float(np.median(values)), 2)
            if k.endswith("_root"):
                x[k + "_n"] = len(values)
    return x


if __name__ == "__main__":
    torch.set_num_threads(2)
    env = load()
    data = []
    report = {}
    import sys

    for name in sys.argv[1:] or [
        "stopped_control",
        "stopped_main",
        "d4_rollout",
        "d4_source",
    ]:
        rr = diagnostic(name, env)
        data += rr
        report[name] = summary(rr)
        report[name + "_pure"] = summary([r for r in rr if r["pure"]])
    output = BASE if len(sys.argv) == 1 else ROOT / sys.argv[1]
    output.mkdir(exist_ok=True, parents=True)
    with (output / "reach.csv").open("w") as fp:
        w = csv.DictWriter(fp, sorted(set().union(*(r.keys() for r in data))))
        w.writeheader()
        w.writerows(data)
    (output / "reach.json").write_text(json.dumps(report, indent=2))
