"""Synthetic resets and adversarial table contacts for the final curriculum."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/hoi1"))
from transport import (
    capture_scale,
    elevation,
    first_grip,
    fresh,
    reset,
    reward,
    targets,
    tilt,
    yaw,
)


def box():
    return torch.cartesian_prod(
        torch.tensor([-0.2, 0.2]),
        torch.tensor([-0.25, 0.25]),
        torch.tensor([-0.35, 0.0]),
    )


def check():
    n = 128
    torch.manual_seed(32)
    root = torch.tensor([-0.6, 0.1, 0.85]).repeat(n, 1)
    pos = torch.tensor([0.0, 0.0, 0.35]).repeat(n, 1)
    q = torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(n, 1)
    v = box()
    a = torch.rand(n, 6)
    goal, rot = fresh(root, pos, q, a)
    torch.testing.assert_close(rot.norm(dim=1), torch.ones(n))
    bottom = elevation(goal, rot, v)
    assert (bottom >= -1.0e-5).all() and ((bottom > 0.17) == (a[:, 1] < 0.45)).all()
    torch.testing.assert_close(elevation(pos, yaw(q, a[:, 2] * 6), v), torch.zeros(n))
    torch.testing.assert_close(tilt(q, yaw(q, a[:, 2] * 6)), torch.zeros(n))
    # A 90-degree tip around x does not lift a table leg off the floor.
    turned = torch.tensor([[2**-0.5, 2**-0.5, 0.0, 0.0]])
    torch.testing.assert_close(
        elevation(torch.tensor([[0.0, 0.0, 0.25]]), turned, v),
        torch.zeros(1),
        atol=1.0e-6,
        rtol=1e-6,
    )
    trials = torch.tensor(
        [[0.0, 0.0, 0.0], [0.18, 0.0, 0.0], [0.0, 0.0, 0.0], [0.18, 0.0, 0.0]]
    )
    spin = torch.zeros_like(trials)
    spin[2:, 2] = 0.50
    slow = capture_scale(trials, spin)
    torch.testing.assert_close(slow[:3], torch.tensor([1.60, 1.25, 1.25]))
    assert slow[3] < 1.25
    ids = torch.arange(n)
    command = SimpleNamespace(
        object_pos_w=goal.clone(),
        object_quat_w=rot.clone(),
        object_initial_pos_w=pos.clone(),
        object_initial_quat_w=q.clone(),
    )
    c = SimpleNamespace(
        goal_target=command,
        env=SimpleNamespace(episode_origin=torch.zeros_like(pos)),
        obj_pos_w=pos.clone(),
        obj_quat_w=q,
        obj_lin_vel_w=torch.zeros_like(pos),
        obj_ang_vel_w=torch.zeros_like(pos),
    )
    r = SimpleNamespace(
        command_manager=c,
        goal_damping=True,
        vertices=v,
        feedback_row=ids * 0 - 1,
        feedback_goal=goal.clone(),
        feedback_quat=rot.clone(),
    )
    for key in ("setup_age", "force_run", "partial_run", "region_run"):
        setattr(r, key, ids.clone())
    for key in (
        "partial_success",
        "early",
        "switched",
        "free_goal",
        "acquired",
        "first_ok",
    ):
        setattr(r, key, torch.zeros(n, dtype=torch.bool))
    r.base_height = torch.zeros(n)
    r.target_height = torch.zeros(n)
    r.feedback_row[:3] = ids[:3]
    pos1, q1 = targets(r, c, ids, root, pos, q, 1.0)
    assert not r.free_goal[:3].any() and r.free_goal.sum() > 25
    torch.testing.assert_close(pos1[:3], pos[:3])
    torch.testing.assert_close(command.object_pos_w[:3], goal[:3])
    assert (q1[:, 1:3] == 0).all()
    torch.testing.assert_close(q1.norm(dim=1), torch.ones(n))
    # Two resets with entirely different references must give identical fresh tasks.
    torch.manual_seed(99)
    targets(r, c, ids, root, pos, q, 1.0)
    z = command.object_pos_w.clone()
    command.object_pos_w.fill_(-500.0)
    torch.manual_seed(99)
    targets(r, c, ids, root, pos, q, 1.0)
    torch.testing.assert_close(z[r.free_goal], command.object_pos_w[r.free_goal])
    reset(r, ids)
    on = torch.ones(n, dtype=torch.bool)
    for t in range(20):
        matched = (t >= 5) & (ids == 0)
        bilateral = (ids < 2) | ((t == 3) & (ids == 2))
        first_grip(r, bilateral, matched, ids * 0)
    assert not r.switched[0] and r.switched[1] and not r.switched[2:].any()
    reset(r, ids)
    for t in range(25):
        # Valid first patch up to 5 ticks later. A 6-tick switch is recorded
        # regardless of the fact it is corrected by the scheduled cue.
        first_grip(r, on, (t >= 5) & ((ids == 0) | (t >= 6)), ids * 0 - 32 + t)
    assert not r.early[0] and not r.switched[0] and r.first_ok[0]
    assert r.switched[1] and r.early[1] and not r.first_ok[1]
    reset(r, ids)
    assert not r.switched.any() and (r.setup_age == -1).all()
    # A graded, sustained near-lift earns credit. A ballistic or released object cannot.
    command.object_initial_pos_w[:] = pos
    command.object_pos_w[:] = pos
    command.object_pos_w[:, 2] += 0.50
    r.base_height.zero_()
    r.target_height.fill_(0.5)
    c.obj_pos_w[:, 2] += 0.38
    r.acquired[:] = True
    touch = on[:, None, None].expand(-1, 2, 6).clone()
    touch[1] = False
    for t in range(18):
        value = reward(
            r,
            touch,
            on[:, None].expand(-1, 2),
            ~on,
            ~on,
            ids * 0,
            ids.float() * 0,
            ids.float() * 0,
            ~on,
            on,
        )
        if t == 5:
            c.obj_pos_w[2] = pos[2]
    assert (
        value[0] > value[1]
        and r.partial_success[0]
        and not r.partial_success[1:3].any()
    )
    check = reward(
        r,
        touch,
        on[:, None].expand(-1, 2),
        ~on,
        on,
        ids * 0,
        ids.float() * 0,
        ids.float() * 0,
        on,
        on,
    )
    assert check[0] > check[1] + 12
    # When placing the table on the floor, contact after release is optional.
    r.target_height.fill_(0.0)
    floor = reward(
        r,
        touch,
        on[:, None].expand(-1, 2),
        ~on,
        on,
        ids * 0,
        ids.float() * 0,
        ids.float() * 0,
        on,
        on,
    )
    assert floor[1] > check[1] + 12
    print(
        "Pass: independent target sampling, physical replay, coherent yaw, delayed switching, load and height."
    )


if __name__ == "__main__":
    check()
