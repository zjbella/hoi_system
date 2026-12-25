"""A hand-only command. No elbow, body trajectory, or privileged motion features."""

import torch
import torch.nn.functional as F
from active_adaptation.utils.math import quat_rotate_inverse


def build(r, b, n, total, fingers, rotation, q):
    idx = [b.body_names.index(side + "_wrist_yaw_link") for side in ("left", "right")]
    raw = b.seq["body_pos_w_seq"][:n, :, idx] - b.seq["object_pos_w_seq"][:n, :, None]
    wrist = quat_rotate_inverse(q[:n, :, :2], raw)

    def align(x):
        cloud = (x.reshape(n, -1, 3)[None] @ rotation[:, None]).reshape(4, *x.shape)
        if total == 2 * n:
            cloud = torch.cat(
                (cloud, cloud.flip(3) * x.new_tensor([1.0, -1.0, 1.0])), 1
            )
        return cloud.flatten(0, 1)

    w = align(wrist[:, [5, 7, 9]])
    f = align(fingers[:n, [5, 7, 9]])
    axis = F.normalize(f.mean(-2) - w, dim=-1)
    # Finger proximity is soft, not a binary task requiring one specific distal link.
    weights = torch.exp(-(f - r.center[:, None, :, None]).norm(dim=-1) / 0.055)
    normal = F.normalize(r.center[:, None] - f.mean(-2), dim=-1)
    return (
        torch.cat([w, axis, f.flatten(-2), weights, normal], -1)
        .transpose(1, 2)
        .flatten(2)
    )


def command(detail, active):
    d = detail.unflatten(-1, (3, 33))
    # 3 knots per hand: wrist, touch axis, six relative digit positions and six soft weights.
    v = torch.cat(
        [
            d[..., :6],
            (d[..., 6:24].unflatten(-1, (6, 3)) - d[..., :3].unsqueeze(-2)).flatten(-2),
            d[..., 24:30],
        ],
        -1,
    )
    return (v * active[..., None, None]).flatten(1)


def score(r, pos, touched, active, window, phase, goal):
    c = r.command_manager
    r.ticks += 1
    center = r.center[r.choice]
    # Three object-relative samples at -400, -200 and 0 ms, with smooth timing.
    d = r.program_detail[r.choice].view(-1, 2, 3, 33)
    time = ((phase.float() + 20) / 10).clamp(0, 2)
    select = (1 - (time[:, None] - time.new_tensor([0, 1, 2])).abs()).relu()
    target = (d * select[:, None, :, None]).sum(2)
    wrist = quat_rotate_inverse(
        c.obj_quat_w[:, None].expand(-1, 2, -1),
        c.robot_body_pos_w[:, r.arm_ids] - c.obj_pos_w[:, None],
    )
    direction = F.normalize(pos.mean(-2) - wrist, dim=-1)
    cos = (direction * target[..., 3:6]).sum(-1)
    shape = (pos - target[..., 6:24].reshape_as(pos)).norm(dim=-1).mean(-1)
    reach = (wrist - target[..., :3]).norm(dim=-1)
    patch = torch.stack([s.data.contact_pos_w[:, 0, 0] for s in r.sensors], 1)
    patch = quat_rotate_inverse(
        c.obj_quat_w[:, None].expand(-1, 12, -1), patch - c.obj_pos_w[:, None]
    )
    ok = touched & ((patch.reshape_as(pos) - center[:, :, None]).norm(dim=-1) <= 0.08)
    match = ok.any(-1) & (cos > 0.25) & (shape < 0.10)
    valid = window & (match | ~active).all(-1) & ~(touched.any(-1) & ~active).any(-1)
    r.run = torch.where(valid, r.run + 1, 0)
    first = (r.run >= 3) & ~r.acquired
    r.acquired |= first
    r.dwell = torch.where(r.acquired & goal, r.dwell + 1, 0)
    stable = (r.dwell >= 25) & ~r.finished
    r.finished |= stable

    def mean(v):
        return (v * active).sum(1) / active.sum(1).clamp_min(1)

    hint = mean(
        0.4 * torch.exp(-reach / 0.16)
        + 0.4 * torch.exp(-shape / 0.08)
        + 0.2 * (cos + 1) / 2
    )
    # Stop paying contact immediately after acquisition. Reward moving toward the pose.
    before = ((phase + 45) / 25).clamp(0, 1) * (phase <= 20) * ~r.acquired
    target = c.goal_target
    dist = (target.object_pos_w - c.obj_pos_w).norm(dim=-1)
    angle = 2 * (target.object_quat_w * c.obj_quat_w).sum(-1).abs().clamp(0, 1).acos()
    err = dist + 0.2 * angle
    progress = torch.where(r.prev >= 0, r.prev - err, 0.0).clamp(-0.05, 0.05)
    r.prev = err.detach()
    if r.effects_curriculum:
        from .transport import reward

        region = (ok.any(-1) | ~active).all(-1)
        return (
            before * hint
            + reward(
                r, touched, active, first, stable, phase, progress, angle, goal, region
            )
        )[:, None]
    return (
        before * hint
        + 5 * first.float()
        + r.acquired * (30 * progress + 1.2 * goal.float())
        + 20 * stable.float()
    )[:, None]


def install_feedback(r, path):
    """Mount only physically accepted, train-family requests; no held-out actor updates."""
    from pathlib import Path

    import numpy as np

    d = Path(path)
    pool = np.load(d / "pool.npz")
    feedback = np.load(d / "feedback.npz")
    if "row" in feedback:
        rows = feedback["row"]
    else:
        # Compatibility with predeclared support pools with one group per host.
        mapping = {
            (int(h), int(l)): i
            for i, (h, l) in enumerate(zip(pool["host"], pool["lane"]))
        }
        assert len(mapping) == len(pool["host"])
        rows = np.array(
            [
                mapping[int(h), int(l)]
                for h, l in zip(feedback["host"], feedback["lane"])
            ]
        )
    assert len(rows) > 0 and (rows >= 0).all()
    for key in ("host", "lane"):
        np.testing.assert_array_equal(feedback[key], pool[key][rows])
    assert (pool["split"][rows] == 0).all()
    if "donor" in pool:
        assert (pool["lane"][rows] >= 2).all()
    if "feedback_profile" in feedback:
        assert str(feedback["feedback_profile"]) == r.command_manager.physics
    assert (pool["host"][rows] // 5 % 5 > 1).all()
    assert pool["active"][rows].all()
    assert np.isfinite(feedback["weight"]).all() and (feedback["weight"] > 0).all()

    def data(name):
        return torch.as_tensor(pool[name][rows], device=r.device)

    r.feedback_host = data("host").long()
    r.feedback_frame = (
        data("frame").long() if "frame" in pool else r.eval_goal[r.feedback_host]
    )
    r.feedback_goal = data("goal").float()
    r.feedback_quat = data("quat").float()
    if "clock" in pool:
        r.feedback_clock = data("clock").long()
        assert ((r.feedback_clock >= 45) & (r.feedback_clock <= 330)).all()
    if "reset_object_pos_w" in pool:
        r.feedback_pos = data("reset_object_pos_w").float()
        r.feedback_obj_quat = data("reset_object_quat_w").float()
    r.feedback_weight = torch.as_tensor(feedback["weight"], device=r.device)
    r.feedback_start = len(r.center)
    r.feedback_row = torch.full_like(r.host, -1)
    detail = canonical(data("detail"), data("center"))
    for key, v in {
        "center": data("center"),
        "paths": data("path"),
        "arm_targets": data("arm")[:, :, :1],
        "active": data("active"),
        "program_detail": detail,
    }.items():
        setattr(r, key, torch.cat((getattr(r, key), v)))
    print(
        "Loaded physics replay",
        len(rows),
        "candidates",
        r.feedback_host.unique().numel(),
        "tasks",
    )


def sample(r, c, ids):
    """PPO remains on-policy. Replay the request with new actions, never replay old rewards."""
    fraction = min(1.0, r.ticks / (0.45 * r.budget))
    if hasattr(r, "feedback_host") and len(ids):
        row = torch.multinomial(r.feedback_weight, len(ids), replacement=True)
        use = torch.rand(len(ids), device=r.device) < 0.35 * fraction
        r.feedback_row[ids] = torch.where(use, row, -1)
        c.clip_ids[ids] = torch.where(use, r.feedback_host[row], c.clip_ids[ids])
        c.local_ids[ids] = torch.where(use, r.feedback_frame[row], c.local_ids[ids])
    return fraction


def canonical(detail, center):
    d = detail.clone().unflatten(-1, (3, 33))
    fingers = d[..., 6:24].unflatten(-1, (6, 3))
    d[..., 24:30] = torch.exp(
        -(fingers - center[:, :, None, None]).norm(dim=-1) / 0.055
    )
    return d.flatten(2)
