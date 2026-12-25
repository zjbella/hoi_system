"""Audit actual Isaac first-episode labels and poses against the raw reference.
Frame 0 is reset. The first transition returns the state and reward of frame 1.
The independent policy_rollout file is compared by name only, never used as labels.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import yaml


def first(x):
    ids = np.flatnonzero(x)
    return int(ids[0]) if ids.size else -1


def norm(x):
    return np.linalg.norm(x, axis=-1)


def angle(x, y):
    return 2 * np.arccos(
        np.clip(
            np.abs((x.astype(float) * y).sum(-1))
            / (norm(x.astype(float)) * norm(y.astype(float))),
            0,
            1,
        )
    )


def hands(labels):
    return labels.reshape(len(labels), 2, 6).any(2) @ np.array([1, 2])


def runs(x):
    return " ".join(
        f"{i}:{['-', 'L', 'R', 'LR'][x[i]]}"
        for i in np.flatnonzero(np.r_[True, x[1:] != x[:-1]])
    )


def read(p):
    with np.load(p, allow_pickle=False) as f:
        return {k: f[k] for k in f.files if k != "object_names"}


def audit(folder, roll):
    path = Path("data/smalltable_42clip_var5.npz")
    raw = read(path)
    b = read("outputs/generated_motion_novel_reconstruct.npz")
    pool = read("outputs/reference_pairs.npz")
    r = read(folder / "alignment_runtime.npz")
    z = read(folder / "native.trace.npz")
    e = read(folder / "first.npz")
    meta = yaml.safe_load(Path("data/meta.yaml").read_text())
    names = raw["motion_names"]
    n = len(names)
    assert np.array_equal(names, b["motion_names"]) and np.array_equal(
        b["reference_indices"], np.arange(n)
    )
    assert str(b["motion_sha256"]) == hashlib.sha256(path.read_bytes()).hexdigest()
    assert np.array_equal(b["body_names"], meta["body_names"]) and np.array_equal(
        z["names"], meta["joint_names"]
    )
    fingers = [meta["body_names"].index(k) for k in b["contact_body_names"]]
    assert np.array_equal(fingers, r["body_order"])
    assert np.array_equal(r["host"], np.arange(n)) and np.array_equal(
        z["host"], r["clip"]
    )
    assert np.array_equal(z["clock"], pool["event"]) and np.array_equal(
        e["length"], z["length"]
    )
    off = np.r_[0, np.cumsum(raw["motion_lengths"])]
    assert np.array_equal(
        pool["event"],
        b["reference_window_start"]
        + (b["joint_pos_seq"].shape[1] - 1) * b["reference_frame_stride"],
    )
    ids = (
        b["reference_window_start"][:, None]
        + np.arange(b["joint_pos_seq"].shape[1]) * b["reference_frame_stride"]
        + off[:-1, None]
    )
    per_body = norm(b["body_pos_w_seq"] - raw["body_pos_w"][ids]).max((1, 2))
    joints = np.abs(b["joint_pos_seq"] - raw["joint_pos"][ids]).max((1, 2))
    per_obj = norm(b["object_pos_w_seq"] - raw["object_pos_w"][ids]).max(1)
    lookup = {}
    if roll.is_file():
        other = read(roll)
        offsets = np.r_[0, np.cumsum(other["motion_lengths"])]
        lookup = {
            str(k).removesuffix("__policy_rollout"): i
            for i, k in enumerate(other["motion_names"])
        }
        assert len(lookup) == len(other["motion_names"])
        other_meta = yaml.safe_load(roll.with_name("meta.yaml").read_text())
        for key in ("body_names", "joint_names"):
            assert other_meta[key] == meta[key]
        assert np.array_equal(other["fps"], raw["fps"])
    rows = []
    for i, name in enumerate(names):
        a, t = off[i : i + 2]
        event = int(pool["event"][i])
        label = raw["contact_label"][a:t][:, fingers] > 0
        h = hands(label)
        if "onset" in r:
            assert int(r["onset"][i]) == first(h)
        cue = int(h[event])
        active = pool["active"][i]
        assert cue == active @ [1, 2] and cue != 0
        p = raw["object_pos_w"][a:t]
        cand = np.flatnonzero(
            (h > 0) & (norm(p - p[0]) > 0.20) & (np.arange(t - a) >= event + 20)
        )
        goal = int(r["goal"][i])
        assert goal == cand[len(cand) // 2]
        length = int(e["length"][i])
        phase = r["reward"][:length, i]
        expected = np.minimum(np.arange(1, length + 1), len(h) - 1)
        assert length <= e["limit"][i]
        s = z["state"][0, i]
        pos = z["state"][1 : 1 + length, i, 60:63]
        err = norm(pos - p[goal])
        turn = angle(
            z["state"][1 : 1 + length, i, 63:67], raw["object_quat_w"][a + goal]
        )
        reached = (err <= 0.15) & (turn <= 0.4)
        force = z["force"][:length, i].astype(float) > 1.0
        touch = hands(force)
        j = first(touch)
        split = (
            "test" if pool["held"][i] else "train" if i // 5 % 5 > 1 else "validation"
        )
        row = dict(
            id=i,
            motion=name,
            split=split,
            frames=len(h),
            onset=first(h),
            left=first(h & 1),
            right=first(h & 2),
            event=event,
            event_minus_onset=event - first(h),
            cue=cue,
            first_both=first(h == 3),
            both_pre_cue=int((h[:event] == 3).any()),
            both_post_cue=int((h[event + 1 : goal + 1] == 3).any()),
            both_before_goal=int((h[: goal + 1] == 3).any()),
            both_full=int((h == 3).any()),
            labels=runs(h),
            goal=goal,
            candidate_count=len(cand),
            horizon=int(e["limit"][i]),
            end=length,
            reset_root_m=norm(s[:3] - raw["body_pos_w"][a, 0]),
            reset_root_rad=angle(s[3:7], raw["body_quat_w"][a, 0]),
            joint_max_rad=np.abs(s[7:60] - raw["joint_pos"][a]).max(),
            tip_max_m=norm(r["tips"][i] - raw["body_pos_w"][a, fingers]).max(),
            root_dv=norm(r["root_v"][i] - raw["body_lin_vel_w"][a, 0]),
            root_dw=norm(r["root_w"][i] - raw["body_ang_vel_w"][a, 0]),
            joint_dv=np.abs(r["joint_v"][i] - raw["joint_vel"][a]).max(),
            object_dv=norm(r["obj_v"][i] - raw["object_lin_vel_w"][a]),
            object_dw=norm(r["obj_w"][i] - raw["object_ang_vel_w"][a]),
            obj_m=norm(s[60:63] - p[0]),
            obj_rad=angle(s[63:], raw["object_quat_w"][a]),
            goal_m=norm(z["goal"][i, :3] - p[goal]),
            goal_rad=angle(z["goal"][i, 3:], raw["object_quat_w"][a + goal]),
            bank_body_m=per_body[i],
            bank_joint_rad=joints[i],
            bank_object_m=per_obj[i],
            phase_bad=int((phase[:, 0] != expected).sum()),
            id_bad=int((phase[:, 1] != i).sum()),
            labels_bad=int(
                (phase[:, 2:] != label[expected]).any(1).sum()
                + int(((r["label0"][i] > 0) != label[0]).any())
            ),
            first_load=j + 1 if j >= 0 else -1,
            load_type=int(touch[j]) if j >= 0 else 0,
            load_both=int((touch == 3).any()),
            max_move_m=norm(pos - p[0]).max(),
            end_move_m=norm(pos[-1] - p[0]),
            closest_m=err.min(),
            end_m=err[-1],
            end_rad=turn[-1],
            pose=int(reached.any()),
            end_pose=int(reached[-1]),
            last_10_pose=int(length >= 10 and reached[-10:].all()),
            timeout=int(e["timeout"][i]),
        )
        for side, sl in [("L", slice(0, 6)), ("R", slice(6, 12))]:
            mask = force[:, sl]
            k = first(mask.any(1))
            row[side + "_first"] = k + 1 if k >= 0 else -1
            row[side + "_patch_m"] = (
                ""
                if k < 0
                else ";".join(
                    str(key) + "=" + ",".join(f"{v:.5f}" for v in pt)
                    for key, pt in zip(
                        b["contact_body_names"][sl][mask[k]],
                        z["patch"][k, i, sl][mask[k]],
                    )
                )
            )
        row["rollout_row"] = lookup.get(name, -1)
        if name in lookup:
            l, u = offsets[lookup[name] : lookup[name] + 2]
            oh = hands(other["contact_label"][l:u][:, fingers] > 0)
            row.update(
                rollout_length=u - l,
                rollout_root_m=norm(
                    other["body_pos_w"][l, 0] - raw["body_pos_w"][a, 0]
                ),
                rollout_joint_rad=np.abs(
                    other["joint_pos"][l] - raw["joint_pos"][a]
                ).max(),
                rollout_initial_obj_m=norm(other["object_pos_w"][l] - p[0]),
                rollout_onset=first(oh),
                rollout_label_diff=int(
                    (h[: min(len(h), len(oh))] != oh[: min(len(h), len(oh))]).sum()
                ),
                rollout_goal_delta_m=norm(
                    other["object_pos_w"][min(u - 1, l + goal)] - p[goal]
                ),
            )
        rows.append(row)
    with (folder / "phase.csv").open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        w.writeheader()
        w.writerows(rows)

    def summary(rows):
        def series(k):
            return np.array([v[k] for v in rows])

        return dict(
            n=len(rows),
            **{
                k: int(series(k).sum())
                for k in (
                    "phase_bad",
                    "id_bad",
                    "labels_bad",
                    "end",
                    "load_both",
                    "pose",
                    "end_pose",
                    "last_10_pose",
                    "timeout",
                )
            },
            **{
                k: np.round(np.percentile(series(k), [50, 100]), 8).tolist()
                for k in (
                    "reset_root_m",
                    "reset_root_rad",
                    "joint_max_rad",
                    "tip_max_m",
                    "root_dv",
                    "root_dw",
                    "object_dv",
                    "object_dw",
                    "joint_dv",
                    "obj_m",
                    "obj_rad",
                    "goal_m",
                    "goal_rad",
                    "bank_body_m",
                    "bank_joint_rad",
                    "bank_object_m",
                    "event_minus_onset",
                    "max_move_m",
                    "closest_m",
                    "end_m",
                )
            },
            first_load_counts=np.bincount(series("load_type"), minlength=4).tolist(),
            moved=int((series("max_move_m") >= 0.2).sum()),
            single=int((series("cue") != 3).sum()),
            single_then_both=int(
                ((series("cue") != 3) & (series("both_post_cue") > 0)).sum()
            ),
            both_then_single=int(
                ((series("cue") != 3) & (series("both_pre_cue") > 0)).sum()
            ),
            single_ever_both=int(
                ((series("cue") != 3) & (series("both_before_goal") > 0)).sum()
            ),
            single_full_both=int(
                ((series("cue") != 3) & (series("both_full") > 0)).sum()
            ),
        )

    result = {
        "all": summary(rows),
        "missing": [v["motion"] for v in rows if v["rollout_row"] == -1],
    }
    if "mass" in r:
        for k in ("mass", "inertia", "table_material", "robot_material"):
            assert np.allclose(r[k], r[k][:1])
        result["physics"] = {
            k: r[k][0].tolist()
            for k in ("mass", "inertia", "table_material", "robot_material")
        }
    for subset in ("train", "test", "validation", "single", "dual", "never_both"):
        result[subset] = summary(
            [
                v
                for v in rows
                if v["split"] == subset
                or subset == "single"
                and v["cue"] != 3
                or subset == "dual"
                and v["cue"] == 3
                or subset == "never_both"
                and not v["both_before_goal"]
            ]
        )
    (folder / "phase.json").write_text(json.dumps(result, indent=2))
    print(result["all"], result["missing"])
    assert not any(result["all"][k] for k in ("phase_bad", "id_bad", "labels_bad"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument(
        "--rollout",
        type=Path,
        default=Path("../weave24/newrl/data/weave/smalltable_rollout.npz"),
    )
    args = ap.parse_args()
    audit(args.folder, args.rollout)
