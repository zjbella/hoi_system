"""Commit selections before executing unseen requests. No simulator or test labels here.

The reference corpus supplies *initial states only*. x,y, yaw, goal magnitude and
mass are intervened on. Each of three methods has its own 8-candidate budget.
The union of all proposals is reported separately and must not be compared as equal cost.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from campaign import goals, initial, pack_external, requests
from deploy import task
from generate import TRANSFER, attach, load, physical_set, posterior, pretrained
from outcomes import read
from scipy.spatial.transform import Rotation

METHODS = ("fixed", "anchor", "response")
K = 8


def external(z, seed, variant):
    rng = np.random.default_rng(seed)
    n = len(z["joint_pos"])
    z["object_pos_w"][:, :2] += rng.uniform(-0.06, 0.06, (n, 2))
    m = Rotation.from_quat(z["object_quat_w"][:, [1, 2, 3, 0]])
    yaw = Rotation.from_euler("z", rng.uniform(-12, 12, (n, 1)), degrees=True)
    z["object_quat_w"] = (yaw * m).as_quat()[:, [3, 0, 1, 2]].astype("f")
    if variant == "transfer":
        gs = goals(z, (0.54, 0.60, 60.0))
        ratios = [1.0, 1.30]
    elif variant in ("coverage", "curriculum"):
        # Shared task definition, independent seeds and disjoint source families.
        # The physical refresh samples a continuum of payloads and heights.
        # The reserved evaluation uses nominal and a fixed heavier load.
        refresh = variant == "curriculum"
        base = z["object_pos_w"]
        forward = base - z["root_pos_w"]
        forward[:, 2] = 0.0
        forward /= np.linalg.norm(forward, axis=1, keepdims=True).clip(0.001)
        R = Rotation.from_euler("z", rng.uniform(-35, 35, (n, 1)), degrees=True)
        direction = R.apply(forward)
        move = base + direction * rng.uniform(0.25 if refresh else 0.30, 0.62, (n, 1))
        lift = base + direction * rng.uniform(0.04, 0.16, (n, 1))
        lift[:, 2] += rng.uniform(0.18 if refresh else 0.25, 0.60, n)
        turn = base + direction * rng.uniform(0.19, 0.36, (n, 1))
        angles = rng.uniform(25, 65, n) * rng.choice([-1, 1], n)
        quat = z["object_quat_w"]
        quat_yaw = Rotation.from_euler("z", angles[:, None], degrees=True)
        out = (quat_yaw * Rotation.from_quat(quat[:, [1, 2, 3, 0]])).as_quat()[
            :, [3, 0, 1, 2]
        ]
        gs = [
            (x.astype("f"), q.astype("f"))
            for x, q in ((move, quat), (lift, quat), (turn, out))
        ]
        ratios = [1.0, 1.50]
    elif variant == "oblique":
        gs = goals(z, (0.41, 0.35, -40.0))
        # Change the effect direction too. The command still uses the initial object frame.
        ang = rng.uniform(18, 45, n) * rng.choice([-1, 1], n)
        R = Rotation.from_euler("z", ang[:, None], degrees=True)
        base = z["object_pos_w"]
        gs = [((base + R.apply(g - base)).astype("f"), q) for g, q in gs]
        ratios = [1.0, 0.85]
    else:
        raise ValueError(variant)
    h, j, a = np.indices((n, len(gs), len(ratios))).reshape(3, -1)
    goal, quat = (np.stack(items, axis=1)[h, j] for items in zip(*gs))
    c = task(
        dict({key: v[h] for key, v in z.items()}, goal_pos_w=goal, goal_quat_w=quat)
    )
    mass = np.asarray(ratios, "f")[a]
    if variant == "curriculum":
        # Pair the goal across one lighter and one heavier trial per start.
        conditions = np.column_stack((rng.uniform(0.65, 1, n), rng.uniform(1, 1.60, n)))
        mass = conditions[h, a].astype("f")
    clock = np.full(len(h), 165, np.int64)
    return h, j, goal, quat, c, mass, clock


def summarize(train, actor):
    """A strong discrete prior: best request ID per goal on TRAIN ONLY."""
    p = read(train / "pool.npz")
    y = read(train / (actor + ".npz"))
    assert (p["lane"] == y["lane"]).all() and (p["host"] == y["host"]).all()
    rows = np.where(p["split"] == 0)[0]
    assert (p["host"][rows] // 5 % 5 > 1).all()
    stats = np.array(
        [
            [
                y["joint"][
                    rows[(p["goal_id"][rows] == j) & (p["lane"][rows] == l)]
                ].mean()
                for l in range(K)
            ]
            for j in range(3)
        ]
    )
    assert np.isfinite(stats).all()
    return stats, str(y["checkpoint"]), str(y["physics"])


def produce(
    out, directory, train, actor, model, seed, variant, repair, scope, refresh=None
):
    if (out / "pool.npz").exists():
        raise FileExistsError("Use a new trial directory.")
    ranker = directory if refresh is None else refresh
    head = load(ranker / "effects.pt")
    flow = load(directory / "response_flow.pt")
    table, policy, profile = summarize(train, actor)
    assert (
        profile == head["profile"] == flow["profile"]
        and policy == head["actor"] == flow["actor"]
    )
    pool = np.load(model / "pool.npz")
    splits = {"all": [1, 2], "val": [1], "test": [2], "feedback": [0]}[scope]
    ids = np.flatnonzero((pool["lane"] == 0) & np.isin(pool["split"], splits))
    host = pool["host"][ids]
    split = pool["split"][ids]
    if variant == "coverage":
        if scope != "test":
            raise ValueError("Coverage uses the entire reserved set only")
        pairs = np.load("outputs/reference_pairs.npz")
        host = np.flatnonzero(pairs["held"] & pairs["active"].all(-1))
        assert (host // 5 % 5 == 0).all() and np.isin(pool["host"][ids], host).all()
        split = np.full_like(host, 2)
    z = initial(host)
    h, j, g, q, c, mass, clock = external(z, seed, variant)
    n = len(h)
    names = np.load("configs/links.npz")
    base = requests(model, z, seed + 1)
    rows = (h[:, None] * K + np.arange(K)).reshape(-1)
    old = attach({key: base[key][rows] for key in TRANSFER}, c, mass, clock, K)
    conditioned = pretrained(c, mass, clock, model, K, seed + 2, names)
    new = physical_set(c, mass, clock, flow, K, seed + 3, names, repair)
    sets = [old, conditioned, new]
    methods = METHODS
    if refresh is not None:
        rec = load(refresh / "response_flow.pt")
        assert rec["actor"] == policy and rec["profile"] == profile
        assert rec["seed"] == flow["seed"] and rec["steps"] == flow["steps"]
        assert rec["target"] == flow["target"] == "request"
        # Same as the first physical round, with additional successful
        # requests from the newly generated training scenes. Identical budget.
        later = physical_set(c, mass, clock, rec, K, seed + 3, names, repair)
        sets.append(later)
        methods = METHODS + ("updated",)
    p = {
        key: np.concatenate(
            [s[key].reshape(n, K, *s[key].shape[1:]) for s in sets], axis=1
        ).reshape(-1, *old[key].shape[1:])
        for key in old
    }
    k = len(sets) * K
    lane = np.tile(np.arange(k), n)
    case = np.repeat(np.arange(n), k)
    p.update(pack_external(z, h[case], g[case], q[case]))
    p.update(
        host=host[h[case]],
        split=split[h[case]],
        lane=lane,
        case=case,
        goal_id=j[case],
        mode_id=lane % K,
        policy=np.asarray(policy),
    )
    picks = {"rule": table.argmax(1)[j], "first": np.zeros(n, "i8")}
    decisions = {
        "rule_table": table,
        "seed": np.array(seed),
        "variant": np.array(variant),
        "profile": np.array(profile),
        "repair": np.array(repair),
        "methods": np.asarray(methods),
        "ranker": np.asarray(str(ranker)),
        "events": np.asarray(head.get("events", ())),
        "response_sample": new["predicted_response"],
    }
    if refresh is not None:
        decisions["updated_sample"] = later["predicted_response"]
    for kind in ("effects", "blind", "score"):
        ck = load(ranker / (kind + ".pt"))
        assert ck["actor"] == policy
        for i, (name, s) in enumerate(zip(methods + ("union",), sets + [p])):
            base = i * K if name != "union" else 0
            f = posterior(s, ck, n)
            key = name + "_" + kind
            picks[key] = base + f["prob"].argmax(1)
            if kind == "effects":
                decisions[name + "_abstain"] = f["abstain"]
                decisions[name + "_utility"] = f["utility"]
                decisions[name + "_valid"] = f["valid"]
                if name == "union":
                    decisions["predicted_effects"] = f["effects"]
                    decisions["predicted_events"] = f["events"]
                print(
                    name,
                    "invalid fraction",
                    round(1 - f["valid"].mean(), 4),
                    "unsupported cases",
                    int(f["abstain"].sum()),
                    "of",
                    n,
                )
                if name != "union":
                    picks[name + "_geometric"] = base + s["quality"].reshape(
                        n, K
                    ).argmax(1)
    # Keep FIRST, the predeclared goal-specific rule, the current anchor and the learned
    # response sampler. Store every nominal held-out scene, regardless of outcome.
    lanes = np.stack(
        [
            picks[key]
            for key in (
                "first",
                "rule",
                "anchor_effects",
                "response_effects",
                "union_effects",
                *(("updated_effects",) if refresh is not None else ()),
            )
        ],
        axis=1,
    )
    p["film"] = (
        (p["split"] == max(splits))
        & (p["mass_ratio"] == 1)
        & (lane[:, None] == lanes[case]).any(1)
    )
    for key in (
        "clock",
        "task",
        "goal",
        "quat",
        "mass_ratio",
        "host",
        "reset_joint_pos",
    ):
        a = p[key].reshape(n, k, *p[key].shape[1:])
        assert (a == a[:, :1]).all(), key
    for key in TRANSFER:
        assert np.isfinite(p[key]).all(), key
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "pool.npz", **p)
    np.savez(out / "decisions.npz", **decisions, **picks)
    files = ["pool.npz", "decisions.npz"]
    (out / "precommit.sha256").write_text(
        "".join(
            hashlib.sha256((out / f).read_bytes()).hexdigest() + "  " + f + "\n"
            for f in files
        )
    )
    print(
        "policy",
        policy,
        "rule",
        table.argmax(1),
        "rollouts",
        len(p["host"]),
        "video",
        p["film"].sum(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("train", type=Path)
    parser.add_argument("--actor", default="wrist")
    parser.add_argument("--model", type=Path, default=Path("outputs/support01"))
    parser.add_argument("--seed", type=int, default=861)
    parser.add_argument(
        "--variant", choices=["transfer", "oblique", "coverage"], default="transfer"
    )
    parser.add_argument(
        "--scope", choices=["all", "val", "test", "feedback"], default="all"
    )
    parser.add_argument("--repair", type=int, default=0)
    parser.add_argument(
        "--refresh",
        type=Path,
        help="Additional flow with newly executed requests. Use the same refreshed selector for all methods.",
    )
    torch.set_num_threads(3)
    produce(**vars(parser.parse_args()))
