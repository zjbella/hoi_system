"""Collect on-generator feedback and preregister new task comparisons."""

import argparse
from pathlib import Path

import numpy as np
import torch
from campaign import pack_external
from feedback_cycle import digest
from generate import TRANSFER, load, physical_set, posterior
from intent_replay import save
from intent_trial import tasks


def build(root, base, archive, inputs, test, seed, kd=False):
    split = 2 if test else 0
    k = 4
    z, host, fam, h, j, g, q, c, mass, clock, _ = tasks(
        archive,
        inputs,
        split=split,
        seed=seed,
        variant="coverage" if test else "curriculum",
    )
    n = len(h)
    flow = load(base / "response_flow.pt")
    old = load(base / "effects.pt")
    assert old["actor"] == flow["actor"] and flow["profile"] == "weave"
    proposals = physical_set(
        c, mass, clock, flow, k, seed + 1, np.load("configs/links.npz")
    )
    heads = [old]
    if test:
        new = load(root / "updated/effects.pt")
        assert new["actor"] == old["actor"]
        assert not np.intersect1d(fam, new["rank"]["family"].numpy()).size
        ablation = "matched.pt" if kd else "without_effect.pt"
        heads.extend([new, load(root / "updated" / ablation)])
    estimates = [posterior(proposals, head, n) for head in heads]
    prob = np.stack([p["prob"] for p in estimates], 1)
    # Repeat each candidate in a shuffled lane to measure simulator variance.
    # Repeats are reconstructed with the stored inverse permutation at evaluation.
    order = np.arange(n * k)
    if test:
        rng = np.random.default_rng(seed + 2)
        groups = order.reshape(n, k)[rng.permutation(n)]
        order = np.r_[order, rng.permuted(groups, axis=1).flatten()]
    case = order // k
    p = {key: proposals[key][order] for key in TRANSFER}
    p.update(pack_external(z, h[case], g[case], q[case]))
    p.update(
        host=host[case],
        case=np.arange(len(case)) // k,
        goal_id=j[case],
        family=fam[case],
        lane=np.arange(len(case)) % k,
        mode_id=order % k,
        task=c[case],
        clock=clock[case],
        mass_ratio=mass[case],
        policy=np.asarray(flow["actor"]),
        split=np.full_like(case, split),
        archive_sha=np.asarray(digest(archive)),
    )
    save(
        root / ("test" if test else "train"),
        p,
        order=order,
        prob=prob,
        pick=prob.argmax(-1),
        blocked=estimates[0]["abstain"],
        seed=seed,
        preview_distillation=kd,
        flow_sha=digest(base / "response_flow.pt"),
        scorer_sha=digest((root / "updated" if test else base) / "effects.pt"),
    )
    print(f"tasks={n}, episodes={len(case)}, split={split}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--kd", action="store_true")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--base", type=Path, default=Path("outputs/intent28/updated"))
    ap.add_argument(
        "--archive",
        type=Path,
        default=Path("../weave24/newrl/data/weave/smalltable_rollout.npz"),
    )
    ap.add_argument("--inputs", type=Path, default=Path("outputs/rollout4/inputs"))
    torch.set_num_threads(3)
    build(**vars(ap.parse_args()))
