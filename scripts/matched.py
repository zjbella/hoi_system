"""Matched A vs B, deployable generated requests, and duplicate-action control."""

import argparse
from pathlib import Path
import numpy as np


def matched(inputs, output, reference_clock):
    z = dict(np.load(inputs / "pool.npz"))
    k = z["lane"].max() + 1
    ix = np.flatnonzero(z["lane"] == 0)
    assert np.all(ix == np.arange(len(ix)) * k)
    rows = np.column_stack([ix, ix + 1, ix + 2, ix]).flatten()
    p = {key: v[rows] for key, v in z.items()}
    p["lane"] = np.tile(np.arange(4), len(ix))
    if reference_clock:
        p["clock"] = np.load("outputs/reference_pairs.npz")["event"][p["host"]]
    p["film"] = p["split"] == 2
    for key in ("arm", "center", "path", "detail", "clock", "task", "host", "goal"):
        assert (p[key][::4] == p[key][3::4]).all()
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "pool.npz", **p)
    print(
        "AA, AB, first FM, AA repeat",
        len(rows),
        "reference clock" if reference_clock else "predicted clock",
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("output", type=Path)
    a.add_argument("--inputs", type=Path, default=Path("outputs/support01"))
    a.add_argument("--reference-clock", action="store_true")
    matched(**vars(a.parse_args()))
