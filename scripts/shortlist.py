"""Optional Isaac preview on a shortlist. No preview is needed for generate.py."""

import argparse
from pathlib import Path

import numpy as np
import torch
from deploy import task
from feedback_cycle import digest
from generate import binding, load, physical_set, posterior, state
from intent_replay import save
from outcomes import read
from rank_preview import rerank


def prepare(source, models, root, k=4, budget=2, seed=370):
    x = read(source)
    if not 1 <= budget <= k or "fixed_clip" in x:
        raise ValueError("Use a free proposal pool and 1 <= budget <= K")
    head = load(models / "effects.pt")
    flow = load(models / "response_flow.pt")
    if (
        head["actor"] != flow["actor"]
        or head["profile"] != flow["profile"]
        or head["profile"] != "weave"
    ):
        raise ValueError("Incompatible executor")
    z, mass, clock = state(x)
    c = task(z)
    n = len(c)
    p = physical_set(
        c,
        mass,
        clock,
        flow,
        k,
        seed,
        np.load("configs/links.npz"),
        object_name=x.get("object_name", "smalltable"),
        object_geom=x.get("object_geom"),
        intent=x.get("intent"),
    )
    pr = posterior(p, head, n)
    if pr["abstain"].any():
        raise ValueError("No supported geometry for one or more rows. Resample first.")
    order = np.argsort(-pr["prob"], axis=1, kind="stable")[:, :budget]
    choice = np.take_along_axis(pr["prob"], order, axis=1)
    idx = (order + np.arange(n)[:, None] * k).flatten()
    rows = np.arange(n).repeat(budget)
    pool = {key: v[idx] for key, v in p.items()}
    pool.update(
        binding({key: v[rows] for key, v in z.items()}, clock[rows], mass[rows], head)
    )
    pool.update(
        lane=np.tile(np.arange(budget), n),
        case=rows,
        proposal=order.flatten(),
        mode_id=order.flatten(),
    )
    save(
        root,
        pool,
        prob=choice,
        original=order,
        seed=seed,
        actor_sha=digest(Path(head["actor"])),
    )


def resolve(root, out):
    # The precommitted proposal order uses only inference-time information.
    for entry in (root / "precommit.sha256").read_text().splitlines():
        sha, name = entry.split()
        if digest(root / name) != sha:
            raise ValueError("Preview pool changed")
    if (root / "wrist_physics_errors.log").stat().st_size:
        raise ValueError("Bad physics")
    b = read(root / "choices.npz")
    p = read(root / "pool.npz")
    n, k = b["prob"].shape
    with np.load(root / "wrist.npz") as y:
        assert y["command_dim"] == 21 and y["physics"] == "weave"
        assert (
            str(y["checkpoint"]) == str(p["policy"])
            and digest(Path(str(p["policy"]))) == b["actor_sha"]
        )
        for key in ("host", "lane"):
            np.testing.assert_array_equal(y[key], p[key])
        # The only outcome used in decision making. No goal/transport result.
        verified = y["settled_request"].reshape(n, k)
    pick = rerank(b["prob"], verified, k)
    ix = np.arange(n) * k + pick
    chosen = {key: (v[ix] if v.ndim else v) for key, v in p.items()}
    chosen.update(
        lane=np.zeros(n, "i8"),
        case=np.arange(n),
        preview_confirmed=verified[np.arange(n), pick],
    )
    save(out, chosen, preview_pick=pick, prob=b["prob"], original=b["original"])
    print(
        "requests",
        n,
        "changed",
        int((pick > 0).sum()),
        "confirmed",
        int(chosen["preview_confirmed"].sum()),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    for name in ("source", "models", "root"):
        prep.add_argument(name, type=Path)
    prep.add_argument("--k", type=int, default=4)
    prep.add_argument("--budget", type=int, default=2)
    prep.add_argument("--seed", type=int, default=370)
    res = sub.add_parser("resolve")
    res.add_argument("root", type=Path)
    res.add_argument("out", type=Path)
    torch.set_num_threads(3)
    kw = vars(a.parse_args())
    (prepare if kw.pop("command") == "prepare" else resolve)(**kw)
