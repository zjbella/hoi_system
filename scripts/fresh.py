"""Train-family-only actor refresh. Every candidate is from the learned conditional flow."""

import argparse
from pathlib import Path

import numpy as np
import torch
from campaign import initial, pack_external
from generate import load, physical_set, posterior
from trial import external


def prepare(d, model, source, seed=712, k=8, variant="curriculum"):
    if (d / "pool.npz").exists():
        raise FileExistsError(d)
    p = np.load(source / "pool.npz")
    host = np.unique(p["host"][p["split"] == 0])
    assert (host // 5 % 5 > 1).all()
    z = initial(host)
    h, j, g, q, c, mass, clock = external(z, seed, variant)
    flow = load(model / "response_flow.pt")
    head = load(model / "effects.pt")
    assert flow["actor"] == head["actor"] and flow["profile"] == head["profile"]
    samples = physical_set(
        c, mass, clock, flow, k, seed + 1, np.load("configs/links.npz")
    )
    f = posterior(samples, head, len(h))
    case = np.repeat(np.arange(len(h)), k)
    lane = np.tile(np.arange(k), len(h))
    samples.update(pack_external(z, h[case], g[case], q[case]))
    samples.update(
        host=host[h[case]],
        split=np.zeros_like(lane),
        lane=lane,
        case=case,
        goal_id=j[case],
        mode_id=lane,
        policy=np.asarray(head["actor"]),
        proposed=f["prob"].argmax(1)[case] == lane,
        admissible=f["valid"],
    )
    assert len(lane) <= 8192
    d.mkdir(exist_ok=True, parents=True)
    np.savez(d / "pool.npz", **samples)
    (d / "collection.txt").write_text(f"{variant} seed={seed} k={k} rows={len(lane)}\n")
    print(
        "Fresh train-only proposals",
        len(lane),
        "geometric pass",
        float(f["valid"].mean()),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("directory", type=Path)
    a.add_argument("model", type=Path)
    a.add_argument("source", type=Path)
    a.add_argument("--variant", choices=("oblique", "curriculum"), default="curriculum")
    args = a.parse_args()
    torch.set_num_threads(3)
    prepare(args.directory, args.model, args.source, variant=args.variant)
