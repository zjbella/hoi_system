"""Paired blank-tick test. Preserve every v00 motion; neither column is a full episode starting at frame 0."""

import argparse
from pathlib import Path

import numpy as np
from film import real, reference, render


def scenes(folders, index):
    raw = [real(p / "native.trace.npz") for p in folders]
    first = [np.load(p / "first.npz") for p in folders]
    for z in first[1:]:
        for k in ("limit", "host", "start_frame"):
            np.testing.assert_array_equal(first[0][k], z[k])
    for i in range(index, len(first[0]["host"]), 20):
        h = int(first[0]["host"][i])
        s = int(first[0]["start_frame"][i])
        clock = int(raw[0][1]["clock"][i])
        n = int(first[0]["limit"][i])
        ref = reference(h, 10000)[s : s + n]
        xs = [r[i] for r, z in raw]
        goal = xs[0][1]
        assert h % 5 == 0 and len(ref) == n
        for x, g in xs:
            np.testing.assert_allclose(g, goal, atol=1e-4)
            np.testing.assert_allclose(x[0], ref[0], atol=1e-4)
        np.testing.assert_allclose(ref[-1, 60:], goal, atol=1e-4)
        yield (
            h,
            ["Reference", "Grip | default reset", "Grip | hold 1 tick"],
            [(ref, goal), *xs],
            clock,
            f"Restart at frame {s}",
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--index", type=int, choices=range(4), default=3)
    ap.add_argument("--step", type=int, choices=[1, 2, 5], default=2)
    args = ap.parse_args()
    paths = [Path("outputs/eval") / ("reset_" + x) for x in ("old", "hold")]
    render(
        Path("outputs/films") / (args.name + ".mp4"),
        scenes(paths, args.index),
        args.step,
        True,
    )
