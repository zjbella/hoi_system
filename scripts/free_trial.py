"""A reference-free request test, with fixed full-factorial substitutions.

A hand-written stationary pose (roughly centered on the training start range),
3 table placements, 3 payloads, 3 goals, 3 choices per scene. Deployment never
reads a reference clip, its frame clock or a rollout result. The paired Isaac
test harness still loads the task's training assets for its fixed scene schema.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

LABELS = ("Horizontal", "Raise", "Turn")
NOMINAL = 1.26648605


def fixture():
    # Joint order is configs/links.npz. Symmetric stand, zero velocities.
    q = np.array(
        [
            -0.11,
            -0.11,
            0,
            0.11,
            -0.11,
            0,
            0.15,
            -0.15,
            0.26,
            0.36,
            0.36,
            -0.14,
            -0.14,
            -0.28,
            -0.28,
            0.30,
            -0.30,
            -0.09,
            0.09,
            -0.60,
            0.60,
            1.03,
            1.03,
            0.07,
            -0.07,
            0.03,
            0.03,
            0.09,
            -0.09,
            0.65,
            0.74,
            0.88,
            0.79,
            0.68,
            0.65,
            0.74,
            0.88,
            0.79,
            0.68,
            0.65,
            0.74,
            0.88,
            0.79,
            0.26,
            0.65,
            0.74,
            0.88,
            0.79,
            0.26,
            0.42,
            0.42,
            0.63,
            0.63,
        ],
        "f",
    )
    assert q.shape == (53,)
    setup, mass, goal = np.indices((3, 3, 3)).reshape(3, -1)
    n = len(goal)
    pos = np.array([[2.25, -0.16, 0.354], [2.36, 0, 0.354], [2.44, 0.18, 0.354]], "f")[
        setup
    ]

    def quat(yaw):
        return (
            Rotation.from_euler("z", yaw, degrees=True)
            .as_quat()[:, [3, 0, 1, 2]]
            .astype("f")
        )

    angle = np.array([-23.0, 0.0, 17.0])[setup]
    pad = np.zeros((n, 3), "f")
    g = pos + np.array([[0.45, 0, 0], [0.08, 0, 0.45], [0.26, 0, 0]], "f")[goal]
    z = {
        "root_pos_w": pad + np.array([0, 0, 0.79], "f"),
        "root_quat_w": quat(np.zeros(n)),
        "joint_pos": np.broadcast_to(q, (n, 53)).copy(),
        "joint_vel": np.zeros((n, 53), "f"),
        "root_lin_vel_w": pad,
        "root_ang_vel_w": pad,
        "object_pos_w": pos,
        "object_quat_w": quat(angle),
        "object_lin_vel_w": pad,
        "object_ang_vel_w": pad,
        "goal_pos_w": g,
        "goal_quat_w": quat(angle + 45 * (goal == 2)),
        "mass_kg": (NOMINAL * np.array([0.65, 1.0, 1.60], "f"))[mass],
        "clock": np.full(n, 165, "i8"),
    }
    return z, setup, goal


def extend(p):
    # Keep each reset and final goal fixed. Substitute the requests independently.
    _, s, g = fixture()
    n = len(s)
    task = np.repeat(np.arange(n), 3)
    src = (np.arange(n) // 3 * 3)[:, None] + np.arange(3)
    src = src.ravel()
    assert not p["abstain"].any() and p["host"].size == n
    assert (s[task] == s[src]).all()
    assert (p["mass_ratio"][task] == p["mass_ratio"][src]).all()
    pool = {"policy": p["policy"]}
    for k in (
        "center",
        "active",
        "arm",
        "path",
        "detail",
        "effect",
        "clip",
        "quality",
        "miss",
        "penetration",
        "proposal",
    ):
        pool[k] = p[k][src]
    for k in (
        "goal",
        "quat",
        "clock",
        "mass_ratio",
        "task",
        *(j for j in p if j.startswith("reset_")),
    ):
        pool[k] = p[k][task]
    pool.update(
        host=np.zeros(len(src), dtype="i8"),
        lane=g[src],
        case=task,
        mode_id=g[src],
        goal_id=g[task],
        setup=s[task],
        film=np.ones(len(src), dtype=bool),
    )
    for k in ("center", "arm", "detail", "path", "active", "clip"):
        v = pool[k].reshape(-1, 3, 3, *pool[k].shape[1:])
        assert (v == v[:, :1]).all()
    return pool


def declare(d):
    p = dict(np.load(d / "selected" / "pool.npz"))
    z, _, _ = fixture()
    for k in z:
        if k.startswith("goal"):
            m = "goal" if k == "goal_pos_w" else "quat"
        elif k == "clock":
            m = k
        elif k == "mass_kg":
            np.testing.assert_allclose(p["mass_ratio"] * NOMINAL, z[k], atol=1e-5)
            continue
        else:
            m = "reset_" + k
        np.testing.assert_allclose(p[m], z[k], atol=1e-5)
    out = extend(p)
    np.savez(d / "pool.npz", **out)
    (d / "precommit.sha256").write_text(
        "".join(
            hashlib.sha256((d / f).read_bytes()).hexdigest() + "  " + f + "\n"
            for f in ("input.npz", "selected/pool.npz", "pool.npz")
        )
    )
    print("Prepared 27 goal-conditioned proposals and 54 intervened tests.")


def report(d, actor):
    for line in (d / "precommit.sha256").read_text().splitlines():
        digest, f = line.split()
        assert hashlib.sha256((d / f).read_bytes()).hexdigest() == digest
    assert not (d / (actor + "_physics_errors.log")).stat().st_size
    p, y = np.load(d / "pool.npz"), np.load(d / (actor + ".npz"))
    assert Path(str(y["checkpoint"])).samefile(str(p["policy"]))
    assert (y["lane"] == p["lane"]).all()
    np.testing.assert_allclose(y["mass_kg"], p["mass_ratio"] * NOMINAL, atol=3e-6)
    table = {}
    for k in (
        "settled_request",
        "first_region",
        "contact",
        "joint",
        "settled_joint",
        "first_joint",
        "stable",
        "end_stable",
        "quiet_end",
        "supported_lift",
        "end_supported",
        "partial",
        "fall",
        "slide",
        "lost_lift",
    ):
        if k == "quiet_end" and k not in y:
            continue
        matrix = y[k].astype(int).reshape(-1, 3, 3).sum(0)
        table[k] = {
            "by_goal_source": matrix.tolist(),
            "own": int(np.trace(matrix)),
            "substituted": int(matrix.sum() - np.trace(matrix)),
        }
    slide = y["slide"].reshape(-1, 3, 3)[:, 0]
    lift = y["supported_lift"].reshape(-1, 3, 3)[:, 1]
    joint = y["joint"].reshape(-1, 3, 3)
    stats = {
        "metrics": table,
        "goal_and_source_order": LABELS,
        "per_cell": 9,
        "same_command_out_of_27": {
            "slide_and_support": int((slide & lift).sum()),
            "strict_xy_and_raise": int((joint[:, 0] & joint[:, 1]).sum()),
        },
    }
    (d / "summary.json").write_text(json.dumps(stats, indent=2))
    for k in ("contact", "first_region", "joint", "stable", "supported_lift", "fall"):
        print(k, table[k])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["input", "declare", "report"])
    ap.add_argument("directory", type=Path)
    ap.add_argument("--actor", default="program")
    a = ap.parse_args()
    a.directory.mkdir(parents=True, exist_ok=True)
    if a.step == "input":
        np.savez(a.directory / "input.npz", **fixture()[0])
    if a.step == "declare":
        declare(a.directory)
    if a.step == "report":
        report(a.directory, a.actor)
