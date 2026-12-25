"""Contact-conditioned physical outcomes. All times are in 50 Hz policy frames.

Object anchor displacement is different from whole-table clearance. Measure the
lowest mesh vertex including the legs. A brief launch is not a sustained lift.
No reference is read. These measures never enter the actor observation.
"""

from pathlib import Path

import numpy as np
import torch


def multiply(a, b):
    x, y = a[..., 1:], b[..., 1:]
    return torch.cat(
        (
            a[..., :1] * b[..., :1] - (x * y).sum(-1, keepdim=True),
            a[..., :1] * y + b[..., :1] * x + torch.linalg.cross(x, y),
        ),
        -1,
    )


def inverse(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def rotate(q, x):
    v = 2 * torch.linalg.cross(q[..., 1:], x)
    return x + q[..., :1] * v + torch.linalg.cross(q[..., 1:], v)


def logmap(q):
    q = torch.where(q[..., :1] < 0, -q, q)
    n = q[..., 1:].norm(dim=-1, keepdim=True)
    return q[..., 1:] * (2 * torch.atan2(n, q[..., :1])) / n.clamp_min(1e-7)


def mesh_corners(path="data/objects/smalltable/smalltable.obj"):
    return np.asarray(
        [
            [float(v) for v in line.split()[1:4]]
            for line in (Path(__file__).resolve().parents[1] / path)
            .read_text()
            .splitlines()
            if line.startswith("v ")
        ],
        dtype=np.float32,
    )


def clearance(pose, corners):
    v = pose[..., 3:]
    z = rotate(inverse(v), v.new_tensor([0.0, 0.0, 1.0]).expand_as(v[..., 1:]))
    return (z @ corners.T).amin(-1) + pose[..., 2]


def set_payload(c, pool, device):
    """Only in physical experiments. Scale rigid-body mass AND inertia coherently."""
    view = c.object.root_physx_view
    m, inertia = view.get_masses().clone(), view.get_inertias().clone()
    nominal = m.clone()
    print(
        "Nominal inertia (kg m2)",
        inertia[0].flatten().tolist(),
        "COM",
        view.get_coms()[0].flatten().tolist(),
        flush=True,
    )
    if "mass_ratio" in pool:
        scale = torch.as_tensor(pool["mass_ratio"], device=m.device, dtype=m.dtype)
        assert scale.shape == (len(m),) and ((scale >= 0.5) & (scale <= 2.0)).all()
        m *= scale.reshape(len(m), *([1] * (m.ndim - 1)))
        inertia *= scale.reshape(len(m), *([1] * (inertia.ndim - 1)))
        indices = torch.arange(len(m))
        view.set_masses(m, indices)
        view.set_inertias(inertia, indices)
        torch.testing.assert_close(view.get_masses(), m)
        torch.testing.assert_close(view.get_inertias(), inertia)
    print(
        "Measured table mass (kg), nominal/min/max",
        float(nominal.mean()),
        float(m.min()),
        float(m.max()),
        flush=True,
    )
    return m.to(device).flatten()


def streak(m, n):
    """True at the END of each run of at least n consecutive true ticks."""
    c = torch.nn.functional.pad(m.int().cumsum(0), (0, 0, 1, 0))
    if m.size(0) < n:
        return torch.zeros_like(m, dtype=torch.bool)
    return torch.nn.functional.pad(c[n:] - c[:-n] >= n, (0, 0, n - 1, 0))


def first_grasp(live, both, correct, faithful, event, phase):
    """First bilateral load vs first request, without imposing the clock twice."""
    frames = torch.arange(len(live), device=live.device)[:, None]

    def first(mask):
        return torch.where(mask, frames, len(live) + 10).amin(0)

    tick = first(streak(live & both.bool(), 3))
    region = first(streak(live & correct.bool(), 3))
    aligned = first(streak(live & faithful.bool(), 3))
    found = tick < len(live)
    first_phase = phase.gather(0, tick.clamp_max(len(live) - 1)[None])[0]
    early = found & (first_phase < -10)
    early_ok = early & (region <= tick + 5)
    return {
        "first_loaded_tick": torch.where(found, tick + 1, -1),
        "first_phase": torch.where(found, first_phase, -1000.0),
        "first_region": found & (region <= tick + 5),
        "first_aligned": found & (aligned <= tick + 5),
        "early_matched": early_ok,
        "early_other": early & ~early_ok,
        "other_then_requested": found & (region > tick + 5) & event.any(0),
        "first_in_window": found & (first_phase >= -10) & (first_phase <= 20),
    }


def physical_metrics(
    start, goal, state, live, event, aligned, both, fall, phase, mass, vertices
):
    """state[t,episode,:] = pose(7), normal force on table from 12 finger sensors(3).

    The force is a filtered normal-force signal, not the full support wrench.
    For payload success use physical mass, pose, clearance and simultaneous loaded
    fingers, never estimate load capacity from peak force.
    """
    pose, normal = state.split([7, 3], -1)
    sample = torch.arange(live.size(0), device=live.device)[:, None]
    contact = event.int().cummax(0).values.bool() & live
    hard = aligned.int().cummax(0).values.bool() & live
    corner0 = clearance(start, vertices)
    bottom = clearance(pose, vertices) - corner0
    dst_bottom = clearance(goal, vertices) - corner0
    movement = pose[..., :3] - start[:, :3]
    G = goal[:, :3] - start[:, :3]
    distance = (pose[..., :3] - goal[:, :3]).norm(dim=-1)
    err = 2 * (pose[..., 3:] * goal[:, 3:]).sum(-1).abs().clamp(0, 1).acos()
    progress = 1 - distance / G.norm(dim=-1).clamp_min(0.05)
    h = G[:, :2].norm(dim=-1)
    proj = (movement[..., :2] * G[:, :2]).sum(-1) / h.clamp_min(0.001)
    perp = ((movement[..., :2].square().sum(-1) - proj.square()).clamp_min(0)).sqrt()
    lifted = dst_bottom >= 0.12
    # Separate scoring for high goals vs a horizontal transport. Do not require
    # the same contact point to stay fixed while fingers roll over the rim.
    on = both.bool() & live
    raise_ok = on & (bottom >= 0.70 * dst_bottom) & (err < 0.70)
    shift_ok = on & (proj >= 0.70 * h) & (perp <= 0.18) & (err < 0.70) & (h >= 0.15)
    adequate = torch.where(lifted, raise_ok, shift_ok)
    hold = streak((distance <= 0.15) & (err <= 0.4) & contact, 25)

    # Maximum of 200ms minimum clearance with measured load on both hands.
    def sustained(mask):
        if len(bottom) < 10:
            return torch.zeros_like(h)
        z = bottom.masked_fill(~mask, -1e3)
        return z.unfold(0, 10, 1).amin(-1).amax(0).clamp_min(0)

    def peak(v, mask=live):
        return v.masked_fill(~mask, -1e4).amax(0).clamp_min(0)

    initial_angle = 2 * (start[:, 3:] * goal[:, 3:]).sum(-1).abs().clamp(0, 1).acos()
    # Distinguish first loaded grasp from a late brush after moving the tabletop.
    first_load = streak(on, 3)
    frame_limit = torch.full_like(sample, live.shape[0] + 1)
    onset = torch.where(first_load, sample, frame_limit).amin(0)
    match = torch.where(event, sample, frame_limit).amin(0)
    pre_motion = peak(movement.norm(dim=-1), live & (sample < match - 2))
    # Allow 100 ms of settling while both hands come into contact.
    prior_wrong = (onset + 5 < match) & event.any(0)
    clean = aligned.any(0) & ~prior_wrong & (pre_motion <= 0.05)
    strict_pos = (distance <= 0.15) & (err <= 0.40)
    final_index = live.long().sum(0) - 1

    def last(x):
        return x.gather(0, final_index[None])[0]

    achieved_height = lifted & streak(
        contact & on & (bottom >= 0.70 * dst_bottom), 10
    ).any(0)
    retained = lifted & last(streak(contact & raise_ok, 10)) & ~fall
    # A table can be held up but facing away from the desired yaw. A large
    # SO(3) error by itself does not imply that the load was dropped or tipped.
    # Physical support is measured separately from the original pose metrics.
    up = pose.new_tensor([0.0, 0.0, 1.0])
    normal_now = rotate(pose[..., 3:7], up.expand_as(pose[..., 4:7]))
    normal_wanted = rotate(goal[:, 3:7], up.expand_as(goal[:, 4:7]))
    tilt = (normal_now * normal_wanted).sum(-1).clamp(-1, 1).acos()
    end_tilt = last(tilt)
    # Require geometrically continuous support over 200 ms, allowing two
    # missing force ticks for transient digit rolling. Report strict 10/10 too.
    held_pose = streak(contact & (bottom >= 0.70 * dst_bottom) & (tilt < 0.70), 10)
    summed = torch.nn.functional.pad(on.int().cumsum(0), (0, 0, 1, 0))
    force_count = torch.nn.functional.pad(summed[10:] - summed[:-10], (0, 0, 9, 0))[
        : len(on)
    ]
    supported = held_pose & (force_count >= 8)
    sustained_support = lifted & supported.any(0)
    # A policy can pass through the goal while walking. Check ALL final 25
    # frames relative to the last object pose and require load for high goals.
    finish = pose[final_index, torch.arange(len(mass), device=live.device)]
    tail = live & (sample > final_index - 25)
    drift = peak((pose[..., :3] - finish[:, :3]).norm(dim=-1), tail)
    spin = peak(
        2 * (pose[..., 3:] * finish[:, 3:]).sum(-1).abs().clamp(max=1).acos(), tail
    )
    stopped = (
        last(hold)
        & (drift <= 0.05)
        & (spin <= 0.15)
        & (~lifted | last(supported))
        & ~fall
    )
    tipped = end_tilt > 1.0
    low_end = last(bottom) < 0.40 * dst_bottom
    lost = (achieved_height | sustained_support) & (low_end | tipped | fall)
    out = {
        "quiet_end": stopped,
        "end_drift_m": drift,
        "end_drift_rad": spin,
        "end_clearance": last(bottom),
        "end_tilt": end_tilt,
        "goal_clearance": dst_bottom,
        "height_task": lifted,
        "supported_lift": sustained_support & ~fall,
        "end_supported": lifted & last(supported) & ~fall,
        "end_high": lifted & last(held_pose) & ~fall,
        "dropped": (achieved_height | sustained_support) & low_end,
        "tipped": tipped,
        "yaw_miss": (end_tilt < 0.70) & (last(err) > 1.0),
        "retained_lift": retained,
        "lost_lift": lost,
        "lost_lift_v1": achieved_height & (low_end | (last(err) > 1.0) | fall),
        "precontact_motion": pre_motion,
        "prior_loaded": prior_wrong,
        "clean_contact": clean,
        "clean_joint": clean & (strict_pos & hard).any(0) & ~fall,
        "clean_hold": clean & streak(strict_pos & hard, 25).any(0) & ~fall,
        "clean_partial": clean & streak(adequate & hard, 10).any(0) & ~fall,
        "height_only": lifted
        & streak(contact & on & (bottom >= 0.70 * dst_bottom), 10).any(0)
        & ~fall,
        "raise_fraction": torch.where(
            lifted, sustained(contact & on) / dst_bottom.clamp_min(0.12), 0
        ),
        "mass_kg": mass,
        "initial_angle": initial_angle,
        "clearance_goal": dst_bottom,
        "lift_task": lifted,
        "clearance_peak": peak(bottom),
        "held_lift": sustained(on),
        "requested_held_lift": sustained(contact & on),
        "physical_lift": streak(on & (bottom >= 0.10), 10).any(0) & ~fall,
        "carry": streak(on & (bottom >= 0.10) & contact, 10).any(0) & ~fall,
        "partial_motion": streak(adequate, 10).any(0) & ~fall,
        "partial": streak(adequate & contact, 10).any(0) & ~fall,
        "faithful_partial": streak(adequate & hard, 10).any(0) & ~fall,
        "stable_loaded": (hold & streak(on, 10)).any(0) & ~fall,
        "projected_motion": peak(proj, contact & on),
        "slide": streak(contact & shift_ok & (bottom < 0.05), 10).any(0) & ~fall,
        "early_both": (on & (phase < -10)).any(0),
        "high_air_ticks": (live & (bottom >= 0.10) & ~both.bool()).sum(0),
        "loaded_seconds": (on & contact).sum(0) / 50.0,
        "loaded_progress": peak(progress, contact & on),
        "loaded_rotation_gain": peak(initial_angle - err, contact & on),
        "contact_time": torch.where(event.any(0), event.float().argmax(0) + 1, -1),
    }
    # Supervise effects relative to the end of the first confirmed contact.
    # A 3-frame event ends ~40 ms after its first touch. No-contact and
    # censored outcomes have separate validity masks and zero regression weight.
    origin = event.float().argmax(0)
    col = torch.arange(len(mass), device=live.device)

    def at(t, a):
        return a[t.clamp(0, len(a) - 1), col]

    prev = at(origin, pose)
    contact_q = inverse(prev[:, 3:])
    count = live.sum(0)
    for ticks in (15, 30, 50):
        idx = origin + ticks
        valid = event.any(0) & (idx < count)
        y = at(idx, pose)
        rel = rotate(contact_q, y[:, :3] - prev[:, :3])
        dr = logmap(multiply(contact_q, y[:, 3:]))
        mask = (sample > origin) & (sample <= idx) & live
        loaded = (on & mask).sum(0) / ticks
        impulse = (normal * mask[..., None]).sum(0) / 50
        lift = at(idx, bottom)
        # Keep the raw normal impulse to diagnose additional support or friction.
        vector = torch.cat(
            [rel, dr, lift[:, None], loaded[:, None], rotate(contact_q, impulse)], -1
        )
        out[f"effect_{ticks}"] = torch.where(valid[:, None], vector, 0)
        out[f"valid_{ticks}"] = valid
    return out


def snapshot(c, origin):
    return torch.cat(
        [
            c.robot_anchor_pos_w - origin,
            c.robot_anchor_quat_w,
            c.robot_joint_pos[:, c.motion_joint_ids],
            c.obj_pos_w - origin,
            c.obj_quat_w,
        ],
        1,
    )


class Trace:
    """Compact, unedited recordings of the predeclared subset (all test tasks by default)."""

    def __init__(self, path, c, origin, ids):
        self.ids = ids
        self.path = Path(path)
        self.frames = [snapshot(c, origin)[ids]]
        self.names = (
            list(c.motion_joint_names)
            if hasattr(c, "motion_joint_names")
            else [c.robot.joint_names[int(j)] for j in c.motion_joint_ids]
        )
        self.goal = torch.cat(
            (c.goal_target.object_pos_w - origin, c.goal_target.object_quat_w), 1
        )[ids]
        self.force = []
        self.patch = []

    def append(self, c, origin, force, patch=None):
        self.frames.append(snapshot(c, origin)[self.ids])
        f = force[self.ids]
        self.force.append(f.clone())
        if patch is not None:
            # PhysX reports one mean contact point per link-object pair, not every
            # collision manifold. Mark unloaded pairs absent; zero is a valid position.
            x = patch[self.ids]
            assert x.shape == (*f.shape, 3)
            self.patch.append(torch.where((f > 1)[..., None], x, float("nan")).half())

    def save(self, length, **extras):
        def cpu(x):
            return x.detach().cpu().numpy()

        rows = cpu(self.ids)
        tactile = {}
        if self.patch:
            assert len(self.patch) == len(self.force)
            tactile["patch"] = cpu(torch.stack(self.patch))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.path,
            state=cpu(torch.stack(self.frames)),
            force=cpu(torch.stack(self.force)).astype("f2"),
            length=cpu(length)[rows],
            goal=cpu(self.goal),
            names=np.asarray(self.names),
            rows=rows,
            **tactile,
            **{k: np.asarray(v)[rows] for k, v in extras.items()},
        )


def extract_responses(snapshots, live, event):
    """Measured 50 Hz states subsampled to 10 Hz around the first confirmed cue.

    An earlier bilateral force may be unrelated to the selected region. Use
    the same third consecutive in-window tick as effect_15/30/50. Save actual
    whole-body motion. Do not splice a demonstrated approach to a measured tail.
    """
    t, n = live.shape
    run = event.bool() & live
    col = torch.arange(n, device=live.device)
    tick = run.float().argmax(0).long()
    knots = tick[:, None] + torch.arange(-45, 16, 5, device=live.device)
    valid = run.any(0) & (tick >= 45) & (tick + 15 < live.sum(0))
    x = torch.stack(snapshots)[knots.clamp(0, t - 1), col[:, None]]
    x[~valid] = 0
    x[~valid, :, 3] = 1
    x[~valid, :, 63] = 1
    return {
        "motion": x,
        "motion_valid": valid,
        "event_tick": torch.where(run.any(0), tick + 1, -1),
    }
