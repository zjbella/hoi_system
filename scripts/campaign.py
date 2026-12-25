"""Predeclare exact interventions. Keep data families together and compare at the same start.

Reference host IDs are metadata for grouping; generation uses only the reset
state, object and goal. No episode outcomes are read here.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from deploy import propose, task
from scipy.spatial.transform import Rotation


def checkpoint(file):
    return torch.load(file, map_location="cpu", weights_only=True)


def initial(hosts):
    raw = np.load("data/smalltable_42clip_var5.npz")
    i = (raw["motion_lengths"].cumsum() - raw["motion_lengths"])[hosts]
    z = {
        key: raw[key][i]
        for key in (
            "joint_pos",
            "joint_vel",
            "object_pos_w",
            "object_quat_w",
            "object_lin_vel_w",
            "object_ang_vel_w",
        )
    }
    return dict(
        z,
        root_pos_w=raw["body_pos_w"][i, 0],
        root_quat_w=raw["body_quat_w"][i, 0],
        root_lin_vel_w=np.zeros((len(i), 3), "f"),
        root_ang_vel_w=np.zeros((len(i), 3), "f"),
    )


def goals(z, shift=(0.45, 0.45, 45.0)):
    """push = upright horizontal, raise = upright clearance, turn = mixed yaw and translation."""
    base = z["object_pos_w"]
    forward = base - z["root_pos_w"]
    forward[:, 2] = 0
    forward /= np.linalg.norm(forward, axis=-1, keepdims=True).clip(0.001)
    q = z["object_quat_w"]
    m = Rotation.from_quat(q[:, [1, 2, 3, 0]])
    yaw = (
        (Rotation.from_euler("z", shift[2], degrees=True) * m)
        .as_quat()[:, [3, 0, 1, 2]]
        .astype("f")
    )
    return [
        (base + shift[0] * forward, q),
        (base + 0.09 * forward + np.array([0, 0, shift[1]], "f"), q),
        (base + 0.26 * forward, yaw),
    ]


def pack_external(z, h, g, q):
    return {"reset_" + key: v[h] for key, v in z.items()} | {"goal": g, "quat": q}


def requests(model, z, seed):
    """Same 8 physical hand requests for every branch. 4 proposed for push, 4 for lift."""
    gs = goals(z)
    ctx = np.stack(
        [task(dict(z, goal_pos_w=g, goal_quat_w=q)) for g, q in gs[:2]], axis=1
    )
    flow = checkpoint(model / "flow.pt")
    support = checkpoint(model / "support.pt")
    a = propose(
        ctx.reshape(-1, ctx.shape[-1]),
        flow,
        np.load("configs/links.npz"),
        4,
        seed,
        support=support,
    )
    # Single common clock from the training-set distribution, independent of task and test timings.
    a["clock"] = np.full(len(a["clip"]), 165, dtype=np.int64)
    return a


def factorial(out, model, seed, mini=False, transfer=False):
    pool = np.load(model / "pool.npz")
    h0 = np.flatnonzero(pool["lane"] == 0)
    if mini:
        h0 = np.concatenate([h0[pool["split"][h0] == s][:2] for s in (0, 1, 2)])
    host = pool["host"][h0]
    z = initial(host)
    if transfer:
        rng = np.random.default_rng(seed)
        z["object_pos_w"][:, :2] += rng.uniform(-0.06, 0.06, (len(host), 2))
        yaw = Rotation.from_euler(
            "z", rng.uniform(-12, 12, (len(host), 1)), degrees=True
        )
        z["object_quat_w"] = (
            (yaw * Rotation.from_quat(z["object_quat_w"][:, [1, 2, 3, 0]]))
            .as_quat()[:, [3, 0, 1, 2]]
            .astype("f")
        )
    gs = goals(z, (0.54, 0.60, 60.0) if transfer else (0.45, 0.45, 45.0))
    if not transfer:
        np.testing.assert_allclose(
            task(dict(z, goal_pos_w=pool["goal"][h0], goal_quat_w=pool["quat"][h0])),
            pool["task"][h0],
            atol=1e-5,
        )
    candidates = requests(model, z, seed)
    ratios = np.array([0.65, 1.0, 1.60] if not transfer else [1.0, 1.30], np.float32)
    k = len(candidates["clock"]) // len(host)
    h, j, a, b = np.indices((len(host), len(gs), len(ratios), k)).reshape(4, -1)
    goal, quat = (np.stack(items, axis=1)[h, j] for items in zip(*gs))
    p = {
        name: v[h * k + b]
        for name, v in candidates.items()
        if name not in ("task", "context")
    }
    p.update(pack_external(z, h, goal, quat))
    p["task"] = task(
        dict({name: v[h] for name, v in z.items()}, goal_pos_w=goal, goal_quat_w=quat)
    )
    p.update(
        host=host[h],
        split=pool["split"][h0][h],
        lane=b,
        mode_id=b,
        goal_id=j,
        case=np.arange(len(h)) // k,
        mass_ratio=ratios[a],
    )
    p["film"] = (
        (p["split"] == 2) & (p["mass_ratio"] == 1.0) & np.isin(b, [0, k // 2]) & (j < 2)
    )
    # All modes exactly repeat across task and mass interventions. No future frame is supplied.
    for key in ("clock", "arm", "center", "detail", "clip", "path", "reset_joint_pos"):
        cols = p[key].reshape(len(host), -1, k, *p[key].shape[1:])
        assert (cols == cols[:, :1]).all()
    assert np.isfinite(p["task"]).all()
    print(
        "fixed candidates", len(host), k, len(gs), ratios, "film", int(p["film"].sum())
    )
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "pool.npz", **p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, default=Path("outputs/support01"))
    parser.add_argument("--seed", type=int, default=232)
    parser.add_argument("--mini", action="store_true")
    parser.add_argument("--transfer", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    factorial(**vars(args))
