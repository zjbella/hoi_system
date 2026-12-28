"""Export and render identical contact requests under three different goals."""

import argparse
from pathlib import Path

import numpy as np


def extract(root):
    d = root / "test"
    pool = np.load(d / "pool.npz")
    mask = (pool["lane"] == 9) & (pool["mass_ratio"] == 1)
    first = np.flatnonzero(mask & (pool["goal_id"] == 0))[:3]
    grid = np.array(
        [
            [
                np.flatnonzero(
                    mask & (pool["host"] == pool["host"][i]) & (pool["goal_id"] == j)
                ).item()
                for j in [0, 1, 3]
            ]
            for i in first
        ]
    )
    for key in ("center", "arm", "path", "clip", "clock"):
        x = pool[key][grid]
        assert (x == x[:, :1]).all()
    ix = grid.flatten()
    with np.load(d / "wrist.trace.npz") as t:
        np.testing.assert_array_equal(t["rows"][ix], ix)
        np.savez_compressed(
            d / "fixed.npz",
            state=t["state"][:, ix],
            names=t["names"],
            goal=t["goal"][ix],
            length=t["length"][ix],
            clock=pool["clock"][ix],
            host=pool["host"][ix],
            rows=ix,
        )


def render(path):
    import film as f

    z = dict(np.load(path))
    np.testing.assert_array_equal(z["names"], f.joint_names)
    cases = []
    for i, ids in enumerate(np.arange(len(z["rows"])).reshape(-1, 3)):
        scenes = [(z["state"][: z["length"][j] + 1, j], z["goal"][j]) for j in ids]
        for s, g in scenes[1:]:
            np.testing.assert_allclose(s[0], scenes[0][0][0], atol=1e-4)
        cases.append(
            (
                i,
                ["Move away", "Lift", "Pull closer"],
                scenes,
                int(z["clock"][ids[0]]),
                "Identical contact request",
            )
        )
    f.render(
        path.with_suffix(".mp4"),
        cases,
        step=5,
        show_goal=True,
        scene_name=lambda i: f"G1   /   start {z['host'][3 * i]}   /   nominal mass",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    src = p.parse_args().path
    extract(src) if src.is_dir() else render(src)
