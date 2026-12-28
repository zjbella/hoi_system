"""Matched post-training experiment. The selector and actor stay frozen."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from feedback_cycle import digest, fit


def run(root, base, steps, weight):
    for d in (root / "train", root / "verify"):
        for line in (d / "precommit.sha256").read_text().splitlines():
            sha, name = line.split()
            if digest(d / name) != sha:
                raise ValueError("Changed physics inputs")
    if weight <= 0 or steps < 1:
        raise ValueError("Need positive steps and HER weight")
    for dest, w in [("control", 0.0), ("updated", weight)]:
        out = root / dest
        if out.exists():
            # Resume a completed control if the second update was interrupted.
            m = json.loads((out / "training.json").read_text())
            if (
                m["parent"] != digest(base / "response_flow.pt")
                or m["selector"] != digest(base / "effects.pt")
                or m["labels"] != digest(root / "train/wrist.npz")
                or m["pool"] != digest(root / "train/pool.npz")
                or m["steps"] != steps
                or m["hindsight"].get("max_weight", 0) != w
                or (
                    w
                    and m["hindsight"]["replay_labels"]
                    != digest(root / "verify/wrist.npz")
                )
            ):
                raise ValueError("Existing model does not match requested cycle")
        else:
            fit(base, root, steps=steps, her_weight=w, verify=True, destination=dest)
    with (
        np.load(root / "control/pairs.npz") as a,
        np.load(root / "updated/pairs.npz") as b,
    ):
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--base", type=Path, default=Path("outputs/geom28/updated"))
    p.add_argument("--weight", type=float, default=0.20)
    p.add_argument("--steps", type=int, default=600)
    torch.set_num_threads(3)
    run(**vars(p.parse_args()))
