"""Export fixed-order physics examples or the complete set of admitted HER pairs."""

import argparse
from pathlib import Path

import numpy as np


def extract(root):
    d = root / "test"
    pool = np.load(d / "pool.npz")
    pick = np.load(d / "choices.npz")["pick"]
    grid = np.arange(len(pool["host"])).reshape(len(pick), -1)
    first = grid[:, 0]
    ids = np.flatnonzero(
        (pool["host"][first] == pool["host"][0]) & (pool["mass_ratio"][first] == 1)
    )
    assert np.array_equal(pool["goal_id"][first[ids]], [0, 1, 2])
    idx = np.c_[grid[ids, 0, None] + pick[ids], grid[ids, -1]].flatten()
    with np.load(d / "wrist.trace.npz") as tape:
        np.testing.assert_array_equal(tape["rows"][idx], idx)
        np.savez_compressed(
            d / "preview.npz",
            state=tape["state"][:, idx],
            goal=tape["goal"][idx],
            force=tape["force"][:, idx],
            center=pool["center"][idx],
            patch=tape["patch"][:, idx],
            host=pool["host"][idx],
            length=tape["length"][idx],
            clock=pool["clock"][idx],
            names=tape["names"],
            rows=idx,
        )


def relabel_examples(root, accepted=False):
    v = root / "verify"
    pool = np.load(v / "pool.npz")
    ids = np.arange(min(3, len(pool["host"])))
    if accepted:
        rows = np.load(root / "updated/hindsight.npz")["rows"]
        ids = np.flatnonzero(np.isin(pool["source_row"], rows))
    n = len(ids)
    old = pool["source_row"][ids]
    with (
        np.load(root / "train/wrist.trace.npz") as a,
        np.load(v / "wrist.trace.npz") as b,
    ):
        np.testing.assert_array_equal(a["names"], b["names"])
        out = dict(names=a["names"], original=old)
        for key in ("goal", "length", "host", "clock"):
            out[key] = np.stack([a[key][old], b[key][ids]], 1).reshape(
                n * 2, *b[key].shape[1:]
            )
        for key in ("state", "force", "patch"):
            left, right = a[key][:, old], b[key][:, ids]
            length = max(len(left), len(right))
            x = np.zeros((length, n, 2, *left.shape[2:]), left.dtype)
            x[: len(left), :, 0] = left
            x[: len(right), :, 1] = right
            out[key] = x.reshape(length, n * 2, *left.shape[2:])
        out["center"] = np.repeat(pool["center"][ids], 2, 0)
        np.savez_compressed(v / ("accepted.npz" if accepted else "relabel.npz"), **out)


def render(source):
    import film as f
    import renderer as rt

    z = dict(np.load(source))
    np.testing.assert_array_equal(z["names"], f.joint_names)
    verify = "original" in z
    grid = np.arange(len(z["host"])).reshape(-1, 2 if verify else 3)
    cases = []
    for i, row in enumerate(grid):
        scenes = [(z["state"][: z["length"][r] + 1, r], z["goal"][r]) for r in row]
        for x, g in scenes[1:]:
            np.testing.assert_allclose(x[0], scenes[0][0][0], atol=0.0001)
            if not verify:
                np.testing.assert_allclose(g, scenes[0][1], atol=0.0001)
        cases.append(
            (
                i,
                ["Original goal", "Achieved goal replay"]
                if verify
                else ["Control", "Control + verified HER", "Control replay"],
                scenes,
                int(z["clock"][row[0]]),
                "Same request" if verify else ["Move", "Lift", "Turn"][i],
            )
        )

    def panel(draw, x, y, i, j, t):
        r = grid[i, j]
        for k in range(2):
            ix = slice(6 * k, 6 * k + 6)
            c = z["center"][r, k]
            distance = np.linalg.norm(z["patch"][t - 1, r, ix] - c, axis=-1)
            d = distance[(z["force"][t - 1, r, ix] > 1) & np.isfinite(distance)]
            loaded = t and len(d)
            msg = f"{100 * d.min():.1f} cm" if loaded else "off"
            draw.text(
                (x + 15 + k * 230, y + 4),
                "LR"[k] + " load gap  " + msg,
                font=rt.mono,
                fill="#63dbc4" if loaded and d.min() <= 0.08 else "#f8c981",
            )

    panel.height = 28
    f.render(
        source.with_suffix(".mp4"),
        cases,
        step=5,
        show_goal=True,
        panel=panel,
        scene_name=lambda i: (
            f"Trial {z['original'][i]}"
            if verify
            else f"First start {z['host'][0]}   /   nominal mass"
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--accepted", action="store_true")
    args = p.parse_args()
    if args.path.is_dir():
        if args.verify or args.accepted:
            relabel_examples(args.path, args.accepted)
        else:
            extract(args.path)
    else:
        render(args.path)
