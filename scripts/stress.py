"""Same physical contact under changes of goal, mass and small reset errors.

A sensitivity study, not 1296 independent tasks. Static controller and no
rehearsal for proposal/choice. Each scene gets common flow noise across goals
and mass levels. Nominal payload supplies three fixed commands. The fourth
lane replans from the actual mass; for nominal payload it is a repeat control.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from free_trial import LABELS, NOMINAL, fixture
from outcomes import read
from scipy.spatial.transform import Rotation

R = 12
SHAPE = (3, 3, 3, R, 4)  # setup, payload, target, perturbation, source goal or dynamic


def build(model, d):
    import torch
    from deploy import task
    from generate import TRANSFER, deploy, load

    torch.set_num_threads(3)
    d.mkdir(exist_ok=True, parents=True)
    z, h, g = fixture()
    s = deploy(
        z,
        load(model / "effects.pt"),
        load(model / "response_flow.pt"),
        seed=8147,
        noise_group=h,
    )
    if s["abstain"].any():
        raise RuntimeError("unsupported proposed mode group")
    setup, mass, goal, rep, lane = np.indices(SHAPE).reshape(5, -1)
    ix = setup * 9 + mass * 3 + goal
    src = np.where(lane == 3, ix, setup * 9 + 3 + lane)
    rng = np.random.default_rng(1723)
    noise = rng.uniform(-1, 1, (3, R, 3))
    noise[:, 0] = 0
    perturb = noise[setup, rep]
    state = {k: v[ix].copy() for k, v in z.items()}
    rot = Rotation.from_euler("z", 2.5 * perturb[:, 2], degrees=True)
    for k in ("object", "goal"):
        state[k + "_pos_w"][:, :2] += 0.015 * perturb[:, :2]
        q = Rotation.from_quat(state[k + "_quat_w"][:, [1, 2, 3, 0]])
        state[k + "_quat_w"] = (rot * q).as_quat()[:, [3, 0, 1, 2]].astype("f")
    p = {key: s[key][src] for key in (*TRANSFER, "proposal")}
    p.update(
        {
            "reset_" + k: v
            for k, v in state.items()
            if k.startswith(("object_", "joint_", "root_"))
        }
    )
    p.update(
        goal=state["goal_pos_w"],
        quat=state["goal_quat_w"],
        clock=state["clock"],
        policy=s["policy"],
        host=np.zeros_like(ix),
        lane=lane,
        case=np.arange(len(ix)) // 4,
        goal_id=goal,
        mode_id=g[src],
        task=task(state),
        mass_ratio=state["mass_kg"] / NOMINAL,
        setup=setup,
        repeat=rep,
        film=(rep == 0),
    )
    for key in ("center", "arm", "detail", "path", "active", "clip"):
        x = p[key].reshape(*SHAPE, -1)
        # Each static command is truly fixed across physical interventions.
        np.testing.assert_array_equal(
            x[..., :3, :], np.broadcast_to(x[:, :1, :1, :1, :3, :], x[..., :3, :].shape)
        )
        for j in range(3):
            np.testing.assert_array_equal(x[:, 1, j, :, j], x[:, 1, j, :, 3])
    np.savez(d / "pool.npz", **p)
    (d / "precommit.sha256").write_text(
        hashlib.sha256((d / "pool.npz").read_bytes()).hexdigest() + "  pool.npz\n"
    )
    print("Frozen selections", len(ix), "rollouts")


def summarize(y):
    metrics = {}
    for key in (
        "first_region",
        "contact",
        "joint",
        "first_joint",
        "stable",
        "end_stable",
        "quiet_end",
        "settled_joint",
        "supported_lift",
        "end_supported",
        "lost_lift",
        "slide",
        "fall",
    ):
        if key not in y:
            continue
        z = y[key].astype(bool).reshape(SHAPE)
        own = np.stack([z[:, :, j, :, j] for j in range(3)], 2)
        assert own.shape == z[..., 3].shape
        other = (z[..., :3].sum(-1) - own) / 2
        avg = lambda x: [round(float(v), 4) for v in x.mean((0, 1, 3))]

        def ratio(x):
            return [[round(float(v), 4) for v in u] for u in x.mean((0, 3))]

        cells = z[..., :3].sum(3)
        metrics[key] = {
            "fixed_goal_matched": avg(own),
            "goal_swapped": avg(other),
            "mass_conditioned": avg(z[..., 3]),
            "fixed_goal_matched_by_mass_goal": ratio(own),
            "mass_conditioned_by_mass_goal": ratio(z[..., 3]),
            "nominal_repeat_disagree": int((own[:, 1] != z[:, 1, :, :, 3]).sum()),
            "per_goal_zero_of_12": (cells == 0).sum((0, 1, 3)).tolist(),
            "per_goal_at_least_9_of_12": (cells >= 9).sum((0, 1, 3)).tolist(),
            "by_setup_mass_goal_cue": z.sum(3).tolist(),
        }
    # The very same nominal cue must slide under a horizontal task and support
    # an elevated load under a lifting task on a matched perturbed reset.
    slide = y["slide"].reshape(SHAPE)[:, :, 0, :, :3]
    raise_ok = y["supported_lift"].reshape(SHAPE)[:, :, 1, :, :3]
    both = (slide & raise_ok).sum(2)
    return {
        "order": LABELS,
        "shape": SHAPE,
        "repeats_per_mode_mass": R,
        "nominal_duplicate_n": 3 * 3 * R,
        "same_mode_cells": int(both.size),
        "both_ever_under_same_perturbation": int((both > 0).sum()),
        "both_reliable": int((both >= 9).sum()),
        "paired_both_counts": both.tolist(),
        "metrics": metrics,
    }


def report(d, actor):
    digest = (d / "precommit.sha256").read_text().split()[0]
    assert hashlib.sha256((d / "pool.npz").read_bytes()).hexdigest() == digest
    assert (d / (actor + "_physics_errors.log")).stat().st_size == 0
    y = read(d / (actor + ".npz"))
    p = np.load(d / "pool.npz")
    assert Path(str(y["checkpoint"])).samefile(str(p["policy"]))
    np.testing.assert_array_equal(p["lane"], y["lane"])
    np.testing.assert_allclose(y["mass_kg"], NOMINAL * p["mass_ratio"], atol=5e-6)
    result = summarize(y)
    (d / "summary.json").write_text(json.dumps(result, indent=2))
    print(
        "paired cells >=1 and >=9 / 12",
        result["both_ever_under_same_perturbation"],
        result["both_reliable"],
    )
    for k in ("joint", "stable", "supported_lift", "end_supported"):
        m = result["metrics"][k]
        print(
            k,
            m["fixed_goal_matched"],
            m["goal_swapped"],
            m["mass_conditioned"],
            "repeat mismatch",
            m["nominal_repeat_disagree"],
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("--report", action="store_true")
    a.add_argument("--actor", default="program")
    cfg = a.parse_args()
    if cfg.report:
        report(cfg.root / "stress", cfg.actor)
    else:
        build(cfg.root / "refreshed", cfg.root / "stress")
