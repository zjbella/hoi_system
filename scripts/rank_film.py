"""Replay all nominal goals of the first holdout start. No success filtering."""

import argparse
from pathlib import Path

import numpy as np


def extract(root, changed=False):
    from intent_replay import check
    from outcomes import read
    from rank_preview import rerank

    d = root / "test"
    p, y = check(d)
    b = read(d / "choices.npz")
    n, _, k = b["prob"].shape
    grid = np.arange(n * k).reshape(n, k)
    old, new = b["pick"][:, :2].T
    third = rerank(b["prob"][:, 1], y["settled_request"][grid], k)
    # Preview on pass 1 only. All panels replay the shuffled second run.
    replicas = np.argsort(b["order"][n * k :]).reshape(n, k) + n * k
    r = grid[:, 0]
    ids = np.flatnonzero((p["host"][r] == p["host"][0]) & (p["mass_ratio"][r] == 1))
    np.testing.assert_array_equal(p["goal_id"][r[ids]], np.arange(4))
    if changed:
        ids = np.array(
            [
                np.flatnonzero((p["goal_id"][r] == j) & (new != third))[0]
                for j in range(4)
            ]
        )
    picks = np.stack([old, new, third], axis=1)[ids]
    ix = replicas[ids[:, None], picks].flatten()
    with np.load(d / "wrist.trace.npz") as tape:
        np.testing.assert_array_equal(tape["rows"][ix], ix)
        np.savez_compressed(
            d / ("changed.npz" if changed else "sample.npz"),
            mass=p["mass_ratio"][ix],
            state=tape["state"][:, ix],
            length=tape["length"][ix],
            goal=tape["goal"][ix],
            clock=p["clock"][ix],
            names=tape["names"],
            rows=ix,
            picks=picks,
            host=p["host"][ix],
        )


def render(src):
    import film as f

    z = dict(np.load(src))
    z.setdefault("mass", np.ones(len(z["host"])))
    np.testing.assert_array_equal(z["names"], f.joint_names)
    cases = []
    for i, rows in enumerate(np.arange(len(z["rows"])).reshape(-1, 3)):
        scenes = [(z["state"][: z["length"][r] + 1, r], z["goal"][r]) for r in rows]
        for x, g in scenes[1:]:
            np.testing.assert_allclose(x[0], scenes[0][0][0], atol=0.0001)
            np.testing.assert_allclose(g, scenes[0][1], atol=0.0001)
        titles = [
            f"{name}   /   {v + 1}"
            for name, v in zip(["HER", "Rank", "Rank + preview"], z["picks"][i])
        ]
        cases.append(
            (
                i,
                titles,
                scenes,
                int(z["clock"][rows[0]]),
                ["Move", "Lift", "Turn", "Pull"][i],
            )
        )
    f.render(
        src.with_suffix(".mp4"),
        cases,
        step=5,
        show_goal=True,
        scene_name=lambda i: (
            f"G1   /   start {z['host'][i * 3]}   /   {z['mass'][i * 3]:g}x mass   /   replay 2"
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--changed", action="store_true")
    args = parser.parse_args()
    src = args.path
    extract(src, args.changed) if src.is_dir() else render(src)
