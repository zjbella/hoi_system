"""Mass-only interventions for every held start. Same request fed to all lanes."""

import argparse
from pathlib import Path

import numpy as np
from contact_panel import ContactPanel, contact_trace
from film import real, render
from payload import NOMINAL, RATIOS, K


def scenes(d, actor, panel, comparison=False):
    p = np.load(d / "pool.npz")
    a = np.load(d / "decisions.npz")
    states, z = real(d / (actor + ".trace.npz"))
    rows = z["rows"]
    np.testing.assert_array_equal(rows, np.flatnonzero(p["film"]))
    lookup = {v: i for i, v in enumerate(rows)}
    tactile = contact_trace(z)
    centers = p["center"]
    for i, h in enumerate(a["hosts"]):

        def key(variant, j, i=i):
            return (i * len(RATIOS) + j) * (2 * K) + a[variant][i, j]

        if comparison:
            plan = [(v, j) for j in (4, 5) for v in ("fixed", "regenerate")]
            titles = [
                f"{NOMINAL * RATIOS[j]:.2f} kg / "
                + ("Fixed" if v == "fixed" else "Replan")
                for v, j in plan
            ]
            note = "Target +50cm  /  fixed vs payload-conditioned"
        else:
            plan = [("fixed", j) for j in (0, 2, 4, 5)]
            titles = [f"{NOMINAL * RATIOS[j]:.2f} kg" for _, j in plan]
            note = "Same request  /  target +50cm"
        pool_rows = [key(v, j) for v, j in plan]
        if not comparison:
            for name in ("clip", "detail", "center"):
                x = p[name][pool_rows]
                np.testing.assert_array_equal(x, np.broadcast_to(x[:1], x.shape))
        lanes = [states[lookup[k]] for k in pool_rows]
        for x, g in lanes:
            np.testing.assert_allclose(x[0], lanes[0][0][0], atol=1e-4)
            np.testing.assert_allclose(g, lanes[0][1], atol=1e-4)
        panel.append([(tactile, lookup[k], centers[k]) for k in pool_rows])
        yield int(h), titles, lanes, 165, note


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("directory", type=Path)
    ap.add_argument("--actor", default="program")
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--comparison", action="store_true")
    opt = ap.parse_args()
    panel = ContactPanel()
    render(
        Path("outputs/films") / (opt.name + ".mp4"),
        scenes(opt.directory, opt.actor, panel, opt.comparison),
        opt.step,
        True,
        panel=panel,
    )
