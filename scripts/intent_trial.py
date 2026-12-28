"""Precommit the 2 x 3 generator/scorer factorial and fixed-command probes."""

import argparse
from pathlib import Path

import numpy as np
import torch
from campaign import pack_external
from deploy import task
from effect_flow import sample
from generate import TRANSFER, load, physical_set, posterior
from her_pool import starts
from intent_replay import save
from outcomes import infer
from trial import external

K = 4
SEED = 77819


def tasks(archive, inputs, *, split=2, seed=SEED, variant="coverage"):
    host, fam, z = starts(archive, inputs, split)
    h, j, g, q, c, mass, clock = external(z, seed, variant)
    # 4 goals x 2 masses, one reset for every family/variant. Pull is a
    # signed displacement opposite the pelvis-to-table direction.
    move = np.flatnonzero(j == 0)
    i = h[move]
    pos = z["object_pos_w"][i]
    axis = pos - z["root_pos_w"][i]
    axis[:, 2] = 0
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    g = np.r_[g, pos - 0.29 * axis]
    q = np.r_[q, z["object_quat_w"][i]]
    source = np.r_[np.arange(len(h)), move]
    h, mass, clock = h[source], mass[source], clock[source]
    j = np.r_[j, np.full(len(move), 3)]
    c = task(dict({k: v[h] for k, v in z.items()}, goal_pos_w=g, goal_quat_w=q))
    common = np.arange(len(move)).reshape(-1, 2)[h, (mass > 1).astype(int)]
    common = move[common]
    np.testing.assert_array_equal(c[:, :-9], c[common, :-9])
    return z, host[h], fam[h], h, j, g, q, c, mass, clock, common


def prepare(root, parent, archive, inputs):
    z, host, fam, h, j, g, q, c, mass, clock, common = tasks(archive, inputs)
    assert not np.intersect1d(fam, np.load(parent / "train/pool.npz")["family"]).size
    base = parent / "updated"
    out = root / "updated"
    old, new = [load(d / "response_flow.pt") for d in (base, out)]
    heads = [
        load(d) for d in (base / "effects.pt", out / "no_her.pt", out / "effects.pt")
    ]
    assert all(
        k["actor"] == old["actor"] and k["profile"] == "weave" for k in [*heads, new]
    )
    n = len(c)
    sets = [
        physical_set(c, mass, clock, f, K, SEED + 1, np.load("configs/links.npz"))
        for f in [old, new]
    ]
    estimates = [[posterior(s, head, n) for head in heads] for s in sets]
    picks = np.array(
        [[p["prob"].argmax(1) for p in row] for row in estimates]
    ).transpose(2, 0, 1)
    picks[:, 1] += K
    blocked = np.array([[p["abstain"] for p in row] for row in estimates]).transpose(
        2, 0, 1
    )
    width = K * 2 + 2
    lane = np.tile(np.arange(width), n)
    case = np.arange(len(lane)) // width
    pool = {}
    for key in TRANSFER:
        a, b = [s[key].reshape(n, K, *s[key].shape[1:]) for s in sets]
        repeat = a[np.arange(n), picks[:, 0, 0]]
        pool[key] = np.concatenate(
            [a, b, repeat[:, None], repeat[common, None]], 1
        ).reshape(len(case), *a.shape[2:])
    pool.update(pack_external(z, h[case], g[case], q[case]))
    pool.update(
        host=host[case],
        case=case,
        goal_id=j[case],
        family=fam[case],
        lane=lane,
        mode_id=lane % K,
        task=c[case],
        clock=clock[case],
        mass_ratio=mass[case],
        policy=np.asarray(new["actor"]),
        split=np.full_like(case, 2),
    )
    scores = np.stack([infer(pool, head)["success_prob"] for head in heads[1:]], 1)
    # Fixed clip and Gaussian draws across all four goals. Actor receives
    # exactly the same 21-D mode on this lane, including the same clock.
    clip = pool["clip"][width - 1 :: width]
    np.testing.assert_array_equal(clip, clip[common])
    _, post = sample(
        c,
        mass,
        clock,
        new,
        8,
        SEED + 2,
        noise_group=common,
        fixed_clip=clip,
        full_response=True,
    )
    save(
        root / "test",
        pool,
        pick=picks,
        blocked=blocked,
        scores=scores,
        common=common,
        seed=SEED,
        fixed_prediction=post.reshape(n, 8, -1).mean(1),
        forecast=sets[1]["forecast"],
        goals=["move", "lift", "turn", "pull"],
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("--parent", type=Path, default=Path("outputs/her28"))
    a.add_argument("--inputs", type=Path, default=Path("outputs/rollout4/inputs"))
    a.add_argument(
        "--archive",
        type=Path,
        default=Path("../weave24/newrl/data/weave/smalltable_rollout.npz"),
    )
    torch.set_num_threads(3)
    prepare(**vars(a.parse_args()))
