"""Only the preselected choices, every nominal scene in a specified variant."""

from pathlib import Path
import argparse
import numpy as np
from film import render, real, names
import renderer as rt


def film(root, variant):
    base = root / "test"
    p = np.load(base / "pool.npz")
    b = np.load(base / "decisions.npz")
    a, z = real(base / "wrist.trace.npz")
    take = {int(r): i for i, r in enumerate(z["rows"])}
    lanes = np.arange(len(p["host"])).reshape(len(b["pick"]), -1)
    rows = lanes[:, 0, None] + b["pick"]
    shown = rows[
        (p["mass_ratio"][rows[:, 0]] == 1) & (p["host"][rows[:, 0]] % 5 == variant)
    ]
    assert len(shown) > 0 and all(int(r) in take for r in shown.flatten())
    phase = ["move", "lift", "rotate"]
    label = ["Demo prior + ranker", "Flow before + ranker", "Flow after + ranker"]
    force = z["force"].astype("f").reshape(len(z["force"]), -1, 2, 6)
    patch = z["patch"].astype("f").reshape(len(z["patch"]), -1, 2, 6, 3)
    center = p["center"]

    def cases():
        for i, row in enumerate(shown):
            kind = phase[int(p["goal_id"][row[0]])]
            scenes = [a[take[int(r)]] for r in row]
            for x, g in scenes[1:]:
                np.testing.assert_allclose(x[0], scenes[0][0][0], atol=1e-4)
                np.testing.assert_allclose(g, scenes[0][1], atol=1e-4)
            yield i, label, scenes, int(p["clock"][row[0]]), kind + "  /  nominal"

    def panel(draw, x, y, i, j, t):
        r = shown[i, j]
        idx = take[int(r)]
        for side in (0, 1):
            u = x + side * 230 + 12
            c = center[r, side] * 100
            load = (force[t - 1, idx, side] > 1) if t else np.zeros(6, bool)
            dist = np.linalg.norm(100 * patch[t - 1, idx, side] - c, axis=-1)
            close = dist[load & np.isfinite(dist)]
            hit = bool(len(close) and close.min() <= 8.0)
            txt = "LR"[side] + f"  xy {c[0]:+.0f},{c[1]:+.0f} cm"
            draw.text((u, y + 5), txt, font=rt.mono, fill="#91b7dc")
            msg = "off" if not len(close) else ("%.1f cm" % close.min())
            draw.text(
                (u, y + 28),
                "Load gap  " + msg,
                font=rt.mono,
                fill="#63dbc4" if hit else "#f8c981",
            )

    panel.height = 58
    render(
        Path("outputs/films") / f"cycle26_v0{variant}.mp4",
        cases(),
        step=5,
        show_goal=True,
        panel=panel,
        scene_name=lambda i: str(names[int(p["host"][shown[i, 0]])]),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("variant", type=int, choices=range(5))
    args = a.parse_args()
    film(args.root, args.variant)
