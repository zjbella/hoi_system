"""Object-relative counterfactual geometry, *not* counterfactual dynamics.

For the same hand at the same time, swap wrist position, orientation, and/or
local finger articulation between reference and physical traces. Decompose
landmark error after all 6 replacement orders to account for interactions.
Only the original physical trajectory has observable contact force.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

PARTS = ("position", "orientation", "fingers")
PERMS = list(itertools.permutations(range(3)))


def components(state, fk):
    pts, origin, rot = fk(state, with_wrist=True)
    obj = Rotation.from_quat(state[:, [64, 65, 66, 63]]).as_matrix()
    local = (pts.reshape(-1, 2, 6, 3) - origin[:, :, None]) @ rot
    offset = (origin - state[:, None, 60:63]) @ obj
    orientation = obj.transpose(0, 2, 1)[:, None] @ rot
    return offset, orientation, local


def rebuild(parts):
    offset, orientation, local = parts
    return (local @ orientation.swapaxes(-1, -2) + offset[..., None, :]).astype("f")


def swap(a, b, i):
    return rebuild(tuple(b[j] if i & (1 << j) else a[j] for j in range(3)))


def apportion(cost):
    gains = np.zeros(3)
    for order in PERMS:
        value = 0
        for j in order:
            new = value | (1 << j)
            gains[j] += cost[value] - cost[new]
            value = new
    gains /= len(PERMS)
    np.testing.assert_allclose(gains.sum(), cost[0] - cost[7], atol=1e-5)
    return dict(zip(PARTS, map(float, gains)))


def chain(parts, state):
    offset, orientation, local = parts
    obj = Rotation.from_quat(state[:, [64, 65, 66, 63]]).as_matrix()
    pelvis = Rotation.from_quat(state[:, [4, 5, 6, 3]]).as_matrix()
    root_R = obj.transpose(0, 2, 1) @ pelvis
    root = (
        obj.transpose(0, 2, 1) @ (state[:, :3] - state[:, 60:63])[..., None]
    ).squeeze(-1)
    arm_R = root_R.transpose(0, 2, 1)[:, None] @ orientation
    arm = (offset - root[:, None]) @ root_R
    return (root, root_R), (arm, arm_R), local


def link(parts):
    (root, root_R), (arm, arm_R), local = parts
    offset = arm @ root_R.transpose(0, 2, 1) + root[:, None]
    rotation = root_R[:, None] @ arm_R
    return rebuild((offset, rotation, local))


def compute(d, env, onset=False):
    from grasp_audit import features, longest, read

    cfg, ref, starts, lengths, pairs, _, labels, boxes, fk = env
    z = read(d / "native.trace.npz")
    assert z["names"].tolist() == cfg["joint_names"]
    assert len(z["host"]) == len(np.unique(z["host"]))
    assert "start_frame" not in z or not z["start_frame"].any()
    rows = []
    for i, h in enumerate(z["host"]):
        t = z["clock"][i]
        end = min(lengths[h] - 1, t + 60)
        np.testing.assert_allclose(z["state"][0, i, :3], ref[starts[h], :3], atol=2e-4)
        if onset:
            active = pairs["active"][h].astype(bool)
            defs = labels[starts[h] : starts[h] + end + 1].reshape(-1, 2, 6)
            # First stable reference force label on a requested hand. Restrict
            # analysis to a short interval, before accumulated transport error.
            yes = defs[:, active].any((1, 2))
            run = np.flatnonzero(np.convolve(yes.astype(int), np.ones(3), "valid") == 3)
            t = int(run[0]) if len(run) else int(t)
            end = min(t + 10, end)
        start = max(t if onset else t - 10, 1)
        idx = np.arange(start, end + 1)
        ids = idx + starts[h]
        good = idx <= z["length"][i]
        raw = ref[ids]
        b = components(raw, fk)
        target = rebuild(b)
        lab = labels[ids].reshape(-1, 2, 6)
        active = pairs["active"][h].astype(bool)
        pinch = features(target, lab, boxes)["pinch"]
        reference = (lab.any(-1) if onset else pinch) & active[None]
        sel = good[:, None] & reference
        record = {
            "host": int(h),
            "hands": int(active.sum()),
            "held": bool(pairs["held"][h]),
            "reference_ticks": int(reference.sum()),
            "live_ticks": int(sel.sum()),
            "eligible": bool(max(longest(m) for m in reference.T) >= 3),
        }
        rows.append(record)
        if not record["eligible"] or not sel.any():
            continue
        sim = z["state"][np.minimum(idx, z["length"][i]), i]
        a = components(sim, fk)
        sensor = (
            z["force"][np.minimum(idx, z["length"][i]).clip(min=1) - 1, i].reshape(
                -1, 2, 6
            )
            > 1
        )
        # All columns use exactly the same timed frames from the active hand.
        mask = sel[:, :, None] & lab
        err = {}
        chain_err = {}
        ca = chain(a, sim)
        cb = chain(b, raw)
        opposed = {}
        for j in range(8):
            pose = swap(a, b, j)
            hybrid = link(tuple(cb[i] if j & (1 << i) else ca[i] for i in range(3)))
            chain_err[j] = float(
                np.linalg.norm(hybrid - target, axis=-1)[mask].mean() * 100
            )
            err[j] = float(np.linalg.norm(pose - target, axis=-1)[mask].mean() * 100)
            geom = features(pose, lab, boxes)["pinch"] & sel
            opposed[j] = float(geom.sum() / sel.sum())
        observed = features(rebuild(a), sensor, boxes)["pinch"] & sel
        record["force_and_opposed"] = float(observed.sum() / sel.sum())
        for j in (0, 3, 4, 7):
            assert abs(chain_err[j] - err[j]) < 1e-4
        record["chain_cm"] = dict(
            zip(
                ("pelvis_in_table", "arm_in_pelvis", "digits"),
                apportion(chain_err).values(),
            )
        )
        record["object_error_cm"] = float(
            100
            * np.linalg.norm(raw[:, 60:63] - sim[:, 60:63], axis=1)[sel.any(-1)].mean()
        )
        record["allocation_cm"] = apportion(err)
        record["errors_cm"] = {str(j): v for j, v in err.items()}
        record["pair_fraction"] = {str(j): v for j, v in opposed.items()}
        # Per-frame within-episode timing oracle, never used as a report metric.
        # The per-frame minimum is a lower bound on any constant shift.
        center = idx[sel.any(-1)]
        around = center[:, None] + np.arange(-10, 11)
        lo, hi = max(0, int(around.min())), min(int(around.max()), int(z["length"][i]))
        window = z["state"][lo : hi + 1, i]
        full = rebuild(components(window, fk))
        live = sel.any(-1)
        shifted = full[(np.clip(around, lo, hi) - lo)]
        dist = np.linalg.norm(shifted - target[live, None], axis=-1)
        best = np.where(mask[live, None], dist, 0).sum((2, 3)).min(1)
        record["timing_floor_cm"] = float(best.sum() / mask.sum() * 100)
        record["wrist_error_cm"] = float(
            np.linalg.norm(a[0] - b[0], axis=-1)[sel].mean() * 100
        )
        diff = a[1][sel].transpose(0, 2, 1) @ b[1][sel]
        record["wrist_error_deg"] = float(
            np.rad2deg(Rotation.from_matrix(diff).magnitude()).mean()
        )
    result = {}
    for group, hands, held in [
        ("single", 1, False),
        ("dual", 2, False),
        ("single_test", 1, True),
        ("dual_test", 2, True),
    ]:
        base = [
            r
            for r in rows
            if r["hands"] == hands and r["eligible"] and (not held or r["held"])
        ]
        use = [r for r in base if r["live_ticks"]]
        if len(use) == 0:
            continue
        summary = {
            "reference": len(base),
            "observed": len(use),
            "reference_ticks": sum(r["reference_ticks"] for r in base),
            "live_ticks": sum(r["live_ticks"] for r in base),
        }
        for k in ["allocation_cm", "chain_cm", "errors_cm", "pair_fraction"]:
            summary[k] = {
                sub: float(np.mean([r[k][sub] for r in use])) for sub in use[0][k]
            }
        for k in [
            "timing_floor_cm",
            "object_error_cm",
            "wrist_error_cm",
            "wrist_error_deg",
            "force_and_opposed",
        ]:
            summary[k] = float(np.mean([r[k] for r in use]))
        result[group] = summary
        print(
            d.name,
            group,
            "live",
            len(use),
            "of",
            len(base),
            "error -> wrist only changed -> fingers only changed",
            *[round(summary["errors_cm"][str(k)], 2) for k in [0, 3, 4]],
            "allocation xyz/R/fingers",
            *[round(v, 2) for v in summary["allocation_cm"].values()],
            "timing floor",
            round(summary["timing_floor_cm"], 2),
        )
    filename = "hand_onset.json" if onset else "hand_breakdown.json"
    (d / filename).write_text(
        json.dumps({"groups": result, "trajectory": rows}, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    import torch
    from grasp_audit import load

    a = argparse.ArgumentParser()
    a.add_argument("directory", type=Path, nargs="+")
    args = a.parse_args()
    torch.set_num_threads(1)
    env = load()
    for d in args.directory:
        compute(d, env)
        compute(d, env, onset=True)
