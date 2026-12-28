"""Run from the repository root after source scripts/env.sh."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from deploy import task
from effects import mesh_corners
from hindsight import check_train, context, pick_pose, relabel


def test_scattered_rows():
    import torch
    from feedback_cycle import effect_targets

    y = dict(
        effect_15=np.arange(6 * 24).reshape(24, 6),
        requested_held_lift=np.arange(24),
        loaded_seconds=np.ones(24),
    )
    ck = dict(em=torch.zeros(8), es=torch.ones(8))
    rows = np.array([0, 16])
    axes = np.tile(np.eye(3), (2, 1, 1))
    actual = effect_targets(y, axes, rows, ck)
    np.testing.assert_array_equal(actual[:, :6], y["effect_15"][rows])
    with np.testing.assert_raises(ValueError):
        effect_targets(y, axes[:1], rows, ck)
    print("PASS scattered verification row indices")


def test_synthetic():
    # Start at 90 degrees about z. Target a translation along world +Y.
    n = 60
    x = np.zeros((n + 1, 7), "f")
    x[:, [3, 6]] = np.sqrt(0.5)
    x[:, 1] = np.clip((np.arange(n + 1) - 10) / 20, 0, 1) * 0.43
    force = np.zeros((n, 12), "f")
    force[9:, [0, 6]] = 2.5
    corners = mesh_corners()
    assert pick_pose(x, force, 10, corners) == (60, "supported_surface")
    assert pick_pose(x, np.zeros_like(force), 10, corners) is None
    assert pick_pose(x, force, 55, corners) is None
    assert pick_pose(x[:35], force[:34], 10, corners) is None
    stationary = x.copy()
    stationary[:, 1] = 0
    assert pick_pose(stationary, force, 10, corners) is None
    raised = x.copy()
    raised[:, 2] = x[:, 1]
    assert pick_pose(raised, force, 10, corners) == (60, "supported_lift")
    release = force.copy()
    release[33:] = 0
    assert pick_pose(raised, release, 10, corners) is None
    assert pick_pose(x, release, 10, corners) == (60, "released")
    release[-1, [0, 6]] = 2.5
    assert pick_pose(x, release, 10, corners) is None
    x[::2, 3:] *= -1
    assert pick_pose(x, force, 10, corners) == (60, "supported_surface")
    z = {
        k: np.zeros((1, 3), "f")
        for k in (
            "root_pos_w",
            "object_pos_w",
            "root_lin_vel_w",
            "root_ang_vel_w",
            "object_lin_vel_w",
            "object_ang_vel_w",
        )
    }
    z.update(
        joint_pos=np.zeros((1, 53), "f"),
        joint_vel=np.zeros((1, 53), "f"),
        object_quat_w=x[:1, 3:],
        root_quat_w=x[:1, 3:],
    )
    p = {"reset_" + k: v for k, v in z.items()}
    p.update(
        goal=np.array([[0.7, 0, 0]], "f"),
        quat=x[:1, 3:],
        family=np.array([2]),
        mass_ratio=np.array([1.5]),
        clock=np.array([165]),
    )
    p.update(
        {
            k: np.zeros(1, int)
            for k in ("split", "case", "lane", "host", "goal_id", "penetration", "miss")
        }
    )
    p["task"] = task(dict(z, goal_pos_w=p["goal"], goal_quat_w=p["quat"]))
    old = p["task"].copy()
    y = {
        k: np.array([False])
        for k in ("goal", "early_other", "fall", "tipped", "dropped", "lost_lift")
    }
    y.update({k: np.array([True]) for k in ("settled_request", "contact", "valid_15")})
    y.update(length=np.array([n]), contact_time=np.array([10]))
    trace = {
        k: p[k] for k in ("case", "lane", "host", "goal_id", "mass_ratio", "clock")
    }
    states = np.zeros((n + 1, 1, 67), "f")
    states[:, 0, 60:] = x
    trace.update(
        state=states,
        force=force[:, None],
        rows=np.array([0]),
        goal=np.c_[p["goal"], p["quat"]],
        length=y["length"],
    )
    label = relabel(p, y, trace)
    np.testing.assert_allclose(label["task"][0, -9:-6], [0.43, 0, 0], atol=1e-6)
    np.testing.assert_allclose(label["task"][0, -6:], [1, 0, 0, 0, 1, 0], atol=1e-6)
    np.testing.assert_array_equal(p["task"], old)
    np.testing.assert_array_equal(context(p, label)["mass_ratio"], p["mass_ratio"])
    for key in ("goal", "fall", "early_other", "tipped", "dropped", "lost_lift"):
        with np.testing.assert_raises(ValueError):
            relabel(p, dict(y, **{key: np.array([True])}), trace)
    for bad in (dict(p, split=np.array([1])), dict(p, family=np.array([5]))):
        with np.testing.assert_raises(ValueError):
            check_train(bad)
    with np.testing.assert_raises(AssertionError):
        relabel(p, y, dict(trace, clock=np.array([143])))
    print(
        "PASS surface, lift, release, retouch, motion, quaternion, frame transform, feedback integrity, splits"
    )


if __name__ == "__main__":
    test_synthetic()
    test_scattered_rows()
