"""Measure matched changes of goal for identical commands. Train families only."""

import argparse
from pathlib import Path

import numpy as np
from deploy import task
from effects import mesh_corners
from feedback_cycle import digest
from hindsight import angle, check_train, pick_pose
from outcomes import audit, group_ids, read


def save(d, pool, **info):
    d.mkdir(parents=True)
    np.savez(d / "pool.npz", **pool)
    np.savez(d / "choices.npz", **info)
    (d / "precommit.sha256").write_text(
        "".join(digest(d / f) + "  " + f + "\n" for f in ("pool.npz", "choices.npz"))
    )


def check(d):
    for line in (d / "precommit.sha256").read_text().splitlines():
        sha, file = line.split()
        if sha != digest(d / file):
            raise ValueError("Changed trial inputs")
    if (d / "wrist_physics_errors.log").stat().st_size:
        raise ValueError("Bad physics")
    p, y = read(d / "pool.npz"), read(d / "wrist.npz")
    audit(p, y)
    assert (
        str(p["policy"]) == str(y["checkpoint"])
        and str(y["physics"]) == "weave"
        and int(y["command_dim"]) == 21
    )
    return p, y


def prepare(root, parent):
    d = parent / "train"
    p, y = check(d)
    check_train(p)
    grid = group_ids(p)
    with np.load(d / "wrist.trace.npz") as tape:
        for k in ("host", "lane", "case", "clock", "mass_ratio"):
            np.testing.assert_array_equal(p[k], tape[k])
        np.testing.assert_array_equal(tape["length"], y["length"])
        state = tape["state"][:, :, 60:67].copy()
        force = tape["force"]
    corners = mesh_corners()
    # A physical outcome can supply a new goal even if another goal was reached
    # earlier. Replay ALL competing requests, including failures, at that goal.
    eligible = (
        y["contact"]
        & y["valid_15"]
        & ~y["fall"]
        & ~y["dropped"]
        & ~y["tipped"]
        & ~y["lost_lift"]
        & (y["precontact_motion"] <= 0.05)
    )
    trials = []
    for rows in grid:
        alternatives = []
        for r in rows[eligible[rows]]:
            n = int(y["length"][r])
            hit = pick_pose(
                state[: n + 1, r], force[:n, r], int(y["contact_time"][r]), corners
            )
            if not hit:
                continue
            tick, kind = hit
            pose = state[tick, r]
            change = max(
                np.linalg.norm(pose[:3] - p["goal"][r]) / 0.08,
                angle(pose[3:], p["quat"][r]) / 0.22,
            )
            if change >= 1:
                alternatives.append(
                    (int(y["first_region"][r]), float(change), r, tick, kind)
                )
        if alternatives:
            _, _, r, tick, kind = max(alternatives)
            trials.append((rows, state[tick, r], r, tick, kind))
        if p["goal_id"][rows[0]] == 0:
            r = rows[0]
            pos = p["reset_object_pos_w"][r]
            forward = pos - p["reset_root_pos_w"][r]
            forward[2] = 0
            forward /= np.linalg.norm(forward)
            # A counterfactual pull probe, never labeled a success until executed.
            trials.append(
                (
                    rows,
                    np.r_[pos - 0.29 * forward, p["reset_object_quat_w"][r]],
                    -1,
                    -1,
                    "pull_probe",
                )
            )
    ix = np.stack([v[0] for v in trials]).flatten()
    k = grid.shape[1]
    goal = np.repeat(np.stack([v[1] for v in trials]), k, axis=0)
    new = {key: v[ix] if v.ndim else v for key, v in p.items()}
    new.update(
        source=ix,
        case=np.arange(len(ix)) // k,
        goal=goal[:, :3],
        quat=goal[:, 3:],
        donor_row=np.repeat([v[2] for v in trials], k),
        tick=np.repeat([v[3] for v in trials], k),
        kind=np.repeat([v[4] for v in trials], k),
    )
    z = {key[6:]: v for key, v in new.items() if key.startswith("reset_")}
    new["task"] = task(dict(z, goal_pos_w=new["goal"], goal_quat_w=new["quat"]))
    np.testing.assert_allclose(new["task"][:, :-9], p["task"][ix, :-9], atol=1e-5)
    save(
        root / "replay",
        new,
        source_sha=digest(d / "pool.npz"),
        feedback_sha=digest(d / "wrist.npz"),
    )
    print(len(ix), "episodes", np.unique(new["kind"], return_counts=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--parent", type=Path, default=Path("outputs/her28"))
    prepare(**vars(parser.parse_args()))
