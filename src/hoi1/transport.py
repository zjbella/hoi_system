"""Final student curriculum and effect credit. All clocks are in 50-Hz ticks.

No geometry from a future state of reference A is used to sample a fresh goal.
The existing object-relative command remains unchanged at 33 numbers.
"""

import math
from pathlib import Path

import torch
from torch.nn.functional import normalize


def yaw(q, angle):
    """World-z rotation of a scalar-first quaternion."""
    c, s = (angle / 2).cos(), (angle / 2).sin()
    w, x, y, z = q.unbind(-1)
    return torch.stack([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w], -1)


def elevation(pos, q, vertices):
    """Exact lowest vertex, including legs. No credit for tipping up one edge."""
    w, x, y, z = q.unbind(-1)
    up = torch.stack(
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x.square() + y.square())],
        -1,
    )
    return pos[:, 2] + (up @ vertices.T).amin(1)


def tilt(a, b):
    """Angle between tabletop normals. Pure twist changes the full goal, not support."""

    def up(q):
        w, x, y, z = q.unbind(-1)
        return torch.stack(
            [
                2 * (x * z + w * y),
                2 * (y * z - w * x),
                1 - 2 * (x.square() + y.square()),
            ],
            -1,
        )

    return (up(a) * up(b)).sum(-1).clamp(-1, 1).acos()


def fresh(root, obj, q, u):
    """Independent horizontal, vertical or combined yaw and translation targets."""
    direction = normalize(obj[:, :2] - root[:, :2], dim=-1, eps=1.0e-5)
    # +/- 35 degrees around the line of approach.
    angle = (2 * u[:, 0] - 1) * math.radians(35)
    a, b = direction.unbind(-1)
    forward = torch.stack(
        [angle.cos() * a - angle.sin() * b, angle.sin() * a + angle.cos() * b], -1
    )
    lift = u[:, 1] < 0.45
    turn = u[:, 1] >= 0.80
    distance = 0.25 + 0.33 * u[:, 2]
    distance = torch.where(turn, 0.18 + 0.18 * u[:, 2], distance)
    distance = torch.where(lift, 0.02 + 0.18 * u[:, 2], distance)
    target = obj.clone()
    target[:, :2] += distance[:, None] * forward
    target[:, 2] += lift * (0.18 + 0.40 * u[:, 3])
    delta = turn * (0.35 + 0.65 * u[:, 4]) * torch.where(u[:, 5] > 0.5, 1.0, -1.0)
    return target, yaw(q, delta)


def initialize(r, c):
    file = (
        Path(__file__).resolve().parents[2] / "data/objects/smalltable/smalltable.obj"
    )
    v = [
        [float(x) for x in ln.split()[1:4]]
        for ln in file.read_text().splitlines()
        if ln.startswith("v ")
    ]
    r.vertices = torch.tensor(v, dtype=torch.float32, device=r.device).unique(dim=0)
    r.free_goal = r.host.bool()
    r.base_height = torch.zeros_like(r.host, dtype=torch.float32)
    r.target_height = r.base_height.clone()
    r.setup_age = torch.full_like(r.host, -1)
    r.force_run = r.host.clone()
    r.region_run = r.host.clone()
    r.first_ok = r.host.bool()
    r.switched = r.host.bool()
    r.early = r.host.bool()
    r.partial_run = r.host.clone()
    r.partial_success = r.host.bool()
    if r.paired or not r.effects_curriculum:
        return
    if c.physics != "weave":
        raise ValueError("Use coherent table mass and inertia for payload training")
    # Startup domain randomization. A parallel environment keeps one mass for its
    # whole life. The executor adapts from feedback, the generator knows the mass.
    view = c.object.root_physx_view
    mass = view.get_masses().clone()
    inertia = view.get_inertias().clone()
    ratio = torch.rand(len(mass), device=mass.device, dtype=mass.dtype) * 0.95 + 0.65
    ratio[::3] = 1.0
    ids = torch.arange(len(mass))
    mass *= ratio.view(-1, *([1] * (mass.ndim - 1)))
    inertia *= ratio.view(-1, *([1] * (inertia.ndim - 1)))
    view.set_masses(mass, ids)
    view.set_inertias(inertia, ids)
    torch.testing.assert_close(view.get_masses(), mass)
    torch.testing.assert_close(view.get_inertias(), inertia)
    r.payload_kg = mass.flatten().to(r.device)
    print(
        "Transport masses (kg)",
        float(mass.min()),
        float(mass.median()),
        float(mass.max()),
        flush=True,
    )


def targets(r, c, ids, root, obj, q, progress):
    """Apply a warm-started curriculum after the start state is known."""
    n = ids.numel()
    target = c.goal_target
    u = torch.rand(n, 13, device=obj.device)
    replay = getattr(r, "feedback_row", None)
    use = (
        torch.zeros(n, dtype=torch.bool, device=obj.device)
        if replay is None
        else replay[ids] >= 0
    )
    independent = (u[:, 6] < 0.60 * progress) & ~use
    obj = obj.clone()
    obj[:, :2] += independent[:, None] * (2 * u[:, 7:9] - 1) * (0.05 * progress)
    q = yaw(q, (2 * u[:, 9] - 1) * math.radians(10) * progress * independent)
    g, quat = fresh(root, obj, q, u)
    ref = target.object_pos_w[ids].clone()
    ref[:, :2] += (2 * u[:, 10:12] - 1) * (0.12 * progress)
    g = torch.where(independent[:, None], g, ref)
    quat = torch.where(independent[:, None], quat, target.object_quat_w[ids])
    if replay is not None:
        j = replay[ids].clamp_min(0)
        g = torch.where(use[:, None], r.feedback_goal[j] + c.env.episode_origin[ids], g)
        quat = torch.where(use[:, None], r.feedback_quat[j], quat)
        if hasattr(r, "feedback_pos"):
            obj = torch.where(
                use[:, None], r.feedback_pos[j] + c.env.episode_origin[ids], obj
            )
            q = torch.where(use[:, None], r.feedback_obj_quat[j], q)
    target.object_pos_w[ids] = g
    target.object_quat_w[ids] = quat
    target.object_initial_pos_w[ids] = obj
    target.object_initial_quat_w[ids] = q
    r.free_goal[ids] = independent
    r.base_height[ids] = elevation(obj, q, r.vertices)
    r.target_height[ids] = elevation(g, quat, r.vertices) - r.base_height[ids]
    return obj, q


def reset(r, ids):
    r.setup_age[ids] = -1
    r.force_run[ids] = 0
    r.region_run[ids] = 0
    r.first_ok[ids] = False
    r.switched[ids] = False
    r.early[ids] = False
    r.partial_run[ids] = 0
    r.partial_success[ids] = False


def first_grip(r, bilateral, region, phase):
    """After first sustained load, allow 100 ms for both regions to settle.

    Remember a wrong first grip even if the actor releases and re-grasps.
    A one-frame brush never counts as a loaded grasp.
    """
    r.force_run = torch.where(bilateral, r.force_run + 1, 0)
    loaded = r.force_run >= 3
    r.setup_age = torch.where((r.setup_age >= 0) | loaded, r.setup_age + 1, r.setup_age)
    # The annotated cue is a loaded pose near motion onset, not the first
    # touch. In 60/135 dual demonstrations, the requested patches are already
    # touched before the scoring window. Only the timed bonus requires the window.
    r.region_run = torch.where(bilateral & region, r.region_run + 1, 0)
    r.first_ok |= (r.region_run >= 3) & (r.setup_age <= 5)
    r.switched |= (r.setup_age >= 5) & ~r.first_ok
    r.early |= loaded & r.switched & (phase < -10)
    return loaded


def capture_scale(velocity, omega):
    """Discourage sweeping through the tolerance set. Never reward resting away from the goal.

    Reallocate (not independently add) pose reward. Scale is 1.25 on
    the half-speed contour, 1.60 at rest and asymptotically 0.90 in transit.
    """
    kinetic = velocity.square().sum(-1) / 0.18**2 + omega.square().sum(-1) / 0.50**2
    return 0.90 + 0.70 / (1 + kinetic)


def reward(r, touched, active, first, stable, phase, progress, angle, goal, region):
    c = r.command_manager
    force = touched.any(-1)
    bilateral = (force | ~active).all(-1) & ~(force & ~active).any(-1)
    loaded = first_grip(r, bilateral, region, phase)
    # A mis-timed or substituted grasp can still recover and earn task credit,
    # but it cannot be as lucrative as a prompt, correct first grasp.
    moved = c.obj_pos_w - c.goal_target.object_initial_pos_w
    pre_motion = moved.norm(dim=-1)
    early_motion = (pre_motion > 0.05) & ~r.acquired
    r.early |= early_motion
    trust = 1.0 - 0.55 * r.switched.float() - 0.20 * r.early.float()
    h = elevation(c.obj_pos_w, c.obj_quat_w, r.vertices) - r.base_height
    target = c.goal_target.object_pos_w - c.goal_target.object_initial_pos_w
    d = target[:, :2].norm(dim=-1).clamp_min(0.05)
    xy = (moved[:, :2] * target[:, :2]).sum(-1) / d
    off = (moved[:, :2].square().sum(-1) - xy.square()).clamp_min(0).sqrt()
    lift = r.target_height >= 0.12
    extent = torch.where(lift, h / r.target_height.clamp_min(0.12), xy / d)
    carry = loaded & r.acquired
    reasonable = torch.where(
        lift, h >= 0.7 * r.target_height, (xy >= 0.7 * d) & (off <= 0.18) & (d >= 0.15)
    )
    r.partial_run = torch.where(
        carry & reasonable & (angle < 0.70), r.partial_run + 1, 0
    )
    newly_partial = (r.partial_run >= 10) & ~r.partial_success
    r.partial_success |= newly_partial
    # Graded motion progress is useful even without reaching the last centimetres.
    lateral = torch.where(lift, torch.ones_like(off), torch.exp(-off / 0.25))
    # Separate support from twist for high targets. The full pose, including
    # yaw, remains in the strict goal, the progress potential and the loss.
    tilt_error = tilt(c.obj_quat_w, c.goal_target.object_quat_w)
    support_error = torch.where(lift, 0.70 * tilt_error + 0.30 * angle, angle)
    useful = extent.clamp(0, 1) * torch.exp(-support_error / 0.70) * lateral * carry
    # A ground-level placement may justifiably be released. Do not award a
    # full airborne success bonus for a launch or resting on the robot's torso.
    support_weight = 1.0 - 0.85 * (lift & ~loaded).float()
    pose_scale = (
        capture_scale(c.obj_lin_vel_w, c.obj_ang_vel_w) if r.goal_damping else 1.25
    )
    avoid = (
        0.50 * (loaded & (phase < -10) & r.switched)
        + 0.35 * (loaded & ~r.acquired & r.switched)
        + 0.25 * early_motion
    )
    return (
        trust
        * (
            6 * first.float()
            + r.acquired * (28 * progress + pose_scale * goal.float() * support_weight)
            + 0.65 * useful
            + 0.50 * (r.partial_run >= 10)
            + 6 * newly_partial.float()
            + 18 * stable.float() * support_weight
        )
        - avoid
    )
