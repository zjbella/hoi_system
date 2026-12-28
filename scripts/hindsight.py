"""Hindsight goal relabeling for the conditional response flow, never actor PPO.

A successful transport to a different pose is evidence for a proposal, not proof
that a policy conditioned on that pose will repeat the transport. Keep real
failure labels unchanged and evaluate new goals by fresh physics rollouts.
"""

import numpy as np
from deploy import task
from effect_flow import matrix
from effects import mesh_corners

WINDOW = 15  # 300 ms, 50 Hz


def angle(q, r):
    return 2 * np.arccos(np.clip(abs((q * r).sum(-1)), 0, 1))


def pick_pose(pose, force, contact, corners):
    """Input includes reset pose. force[i] corresponds to pose[i+1].
    Return a 1-based tick and support type, or None. No reference information.
    """
    if contact < 1 or len(pose) != len(force) + 1 or len(force) < contact + WINDOW:
        return None
    if not np.isfinite(pose).all() or not np.isfinite(force).all():
        return None
    q = pose[:, 3:]
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    if np.max(abs(norm - 1)) > 0.002:
        return None
    q = q / norm
    xyz = pose[:, :3]
    mat = matrix(q)
    up = mat[:, :, 2]
    # Mesh bottom, rather than anchor height, separates tilting and lifting.
    clearance = (mat[:, 2] @ corners.T).min(1) + xyz[:, 2]
    clearance -= clearance[0]
    hands = (force.reshape(-1, 2, 6) > 1).any(-1)
    both = hands.all(-1)
    if both[contact - 1 :].sum() < 10:
        return None
    moved = (np.linalg.norm(xyz - xyz[0], axis=-1) > 0.16) | (angle(q, q[0]) > 0.45)
    tilted = (up @ up[0]) < np.cos(0.30)
    # A released object must stay unloaded and settled until the episode ends.
    # A supported intermediate goal may precede release.
    for t in np.flatnonzero(moved & ~tilted)[::-1]:
        if t < contact + WINDOW:
            break
        window = slice(t - WINDOW + 1, t + 1)
        if np.max(np.linalg.norm(xyz[window] - xyz[t], axis=-1)) > 0.045:
            continue
        if np.max(angle(q[window], q[t])) > 0.14:
            continue
        low = clearance[window]
        loaded = both[t - WINDOW : t]
        if not hands[t - WINDOW :].any() and t == len(force) and abs(low).max() < 0.04:
            return t, "released"
        if loaded.sum() >= 13 and loaded[-1]:
            if low.min() >= 0.08:
                return t, "supported_lift"
            if abs(low).max() < 0.04:
                return t, "supported_surface"
    return None


def check_train(p):
    # The 209-clip rollout archive has missing variants. host//5 is not its family.
    family = p["family"] if "family" in p else p["host"] // 5
    if not ((p["split"] == 0).all() and (family % 5 > 1).all()):
        raise ValueError(
            "Hindsight and preference training require train-only families"
        )


def relabel(p, y, tape):
    check_train(p)
    n = len(p["task"])
    for key in ("case", "lane", "host", "goal_id", "mass_ratio", "clock"):
        np.testing.assert_array_equal(tape[key], p[key])
    np.testing.assert_array_equal(tape["rows"], np.arange(n))
    np.testing.assert_array_equal(tape["length"], y["length"])
    np.testing.assert_allclose(tape["goal"][:, :3], p["goal"], atol=0.0001)
    np.testing.assert_allclose(
        abs((tape["goal"][:, 3:] * p["quat"]).sum(1)), 1, atol=0.0001
    )
    state, force = tape["state"], tape["force"]
    np.testing.assert_allclose(state[0, :, 60:63], p["reset_object_pos_w"], atol=0.0001)
    np.testing.assert_allclose(state[0, :, 7:60], p["reset_joint_pos"], atol=0.0001)
    np.testing.assert_allclose(
        abs((state[0, :, 63:67] * p["reset_object_quat_w"]).sum(1)), 1, atol=0.0001
    )
    if force.shape != (len(state) - 1, n, 12) or np.any(y["length"] >= len(state)):
        raise ValueError("Incomplete 50 Hz physics tape")
    eligible = (
        ~y["goal"]
        & y["settled_request"]
        & y["contact"]
        & y["valid_15"]
        & ~y["early_other"]
        & ~y["fall"]
        & ~y["tipped"]
        & ~y["dropped"]
        & ~y["lost_lift"]
        & (p["miss"] <= 0.060)
        & (p["penetration"] <= 0.035)
    )
    corners = mesh_corners()
    accepted = []
    for i in np.flatnonzero(eligible):
        end = int(y["length"][i])
        hit = pick_pose(
            state[: end + 1, i, 60:67],
            force[:end, i],
            int(y["contact_time"][i]),
            corners,
        )
        if hit:
            accepted.append((i, *hit))
    if not accepted:
        raise ValueError(
            "No reliable alternative goals; collect more physical episodes"
        )
    ix, tick, kind = map(np.asarray, zip(*accepted))
    achieved = state[tick, ix, 60:67].copy()
    original = np.column_stack([p["goal"][ix], p["quat"][ix]])
    reset = {k[6:]: v[ix] for k, v in p.items() if k.startswith("reset_")}
    alt = task(dict(reset, goal_pos_w=achieved[:, :3], goal_quat_w=achieved[:, 3:]))
    np.testing.assert_allclose(alt[:, :-9], p["task"][ix, :-9], atol=2e-5)
    if not np.isfinite(alt).all():
        raise ValueError("Invalid hindsight poses")
    return dict(
        rows=ix,
        tick=tick,
        kind=kind,
        original=original,
        achieved=achieved,
        task=alt,
        case=p["case"][ix],
        original_goal_met=y["goal"][ix],
    )


def context(p, data):
    """Only the destination changes. Keep the request, mesh, clock, mass and reset."""
    ix = data["rows"]
    new = {
        "task": data["task"],
        "mass_ratio": p["mass_ratio"][ix],
        "clock": p["clock"][ix],
    }
    for name in ("object_name", "object_geom"):
        if name in p:
            value = np.asarray(p[name])
            rank = 2 if name == "object_geom" else 1
            new[name] = (
                value[ix]
                if value.ndim == rank and len(value) == len(p["task"])
                else value
            )
    return new


def verified(d, p, y, data):
    """Admit only relabels with new on-target execution under the changed goal."""
    from outcomes import audit, read

    if (d / "wrist_physics_errors.log").stat().st_size:
        raise ValueError("Invalid replay")
    r, v = read(d / "pool.npz"), read(d / "wrist.npz")
    audit(r, v)
    check_train(r)
    for key in ("checkpoint", "physics", "command_dim"):
        np.testing.assert_array_equal(y[key], v[key])
    rows = data["rows"]
    np.testing.assert_array_equal(r["source_row"], rows)
    np.testing.assert_array_equal(r["task"], data["task"])
    np.testing.assert_array_equal(np.c_[r["goal"], r["quat"]], data["achieved"])
    for k, value in p.items():
        if k not in ("goal", "quat", "task", "lane", "case"):
            np.testing.assert_array_equal(r[k], value[rows] if value.ndim else value)
    ok = (
        v["settled_joint"]
        & v["aligned_stable"]
        & v["valid_15"]
        & ~v["tipped"]
        & ~v["dropped"]
        & ~v["lost_lift"]
        & ~v["fall"]
    )
    # A lift must actually clear the ground under load even with a permissive pose threshold.
    ok &= (data["kind"] != "supported_lift") | (v["requested_held_lift"] >= 0.07)
    if not ok.any():
        raise ValueError("No verified hindsight cases")
    return {k: value[ok] for k, value in data.items()}, v, np.flatnonzero(ok)
