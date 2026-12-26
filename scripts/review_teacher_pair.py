"""Render a whole variant of the paired Teacher rollouts in family order.

No physics is repeated in the renderer. Grey cells are inactive, mint is
reference contact or measured force > 1 N at that very simulation step.
"""

import argparse
from pathlib import Path

import numpy as np
from film import render, real, reference, pairs
import renderer as rt


def record(d):
    v, z = real(d / "native.trace.npz")
    a = np.load(d / "alignment_runtime.npz")
    return v, z["force"], z["host"], z["clock"], a["goal"], a["reward"], a["label0"]


def render_pair(output, ctrl, main, var, step):
    a, b = record(ctrl), record(main)
    ids = np.arange(var, 210, 5)
    assert all(np.array_equal(a[k], b[k]) for k in (2, 3, 4, 6))
    assert np.array_equal(a[2], np.arange(210))
    titles = [
        "Reference",
        "PPO symaug  /  " + ctrl.name.removeprefix("control"),
        "Finger + surface  /  " + main.name.removeprefix("main"),
    ]
    labels = np.zeros((int(a[4].max()) + 1, 210, 12), dtype=bool)
    # Policy traces stop on failure. Reference labels must continue even if BOTH
    # actors were reset. Do not use post-reset sensor information for the reference.
    from film import raw, offsets
    import yaml

    names = yaml.safe_load(Path("data/meta.yaml").read_text())["body_names"]
    bodies = np.load("outputs/generated_motion_novel_reconstruct.npz")[
        "contact_body_names"
    ]
    finger = [names.index(s) for s in bodies]
    for h in ids:
        n = int(a[4][h]) + 1
        labels[:n, h] = raw["contact_label"][offsets[h] : offsets[h] + n][:, finger] > 0
        for rec in (a, b):
            length = len(rec[0][h][0]) - 1
            assert np.array_equal(labels[1 : length + 1, h], rec[5][:length, h, 2:])

    def scenes():
        for h in ids:
            target = a[0][h][1]
            first = reference(h, int(a[4][h]) + 1)
            np.testing.assert_allclose(first[-1, 60:63], target[:3], atol=0.0001)
            for rec in (a, b):
                np.testing.assert_allclose(rec[0][h][0][0], first[0], atol=0.0001)
                np.testing.assert_allclose(rec[0][h][1], target, atol=0.0001)
            yield (
                h,
                titles,
                [(first, target), a[0][h], b[0][h]],
                a[3][h],
                ("two hands" if pairs["active"][h].all() else "one hand"),
            )

    def panel(draw, x, y, i, j, t):
        h = ids[i]
        power = None
        if j:
            f = (a, b)[j - 1][1]
            power = f[t - 1, h] if t else np.zeros(12)
            active = power > 1.0
        else:
            active = labels[t, h]
        for side in range(2):
            u = x + 13 + side * 236
            col = "#dbe8f5"
            hand = active[6 * side : 6 * side + 6]
            draw.text((u, y + 19), "LR"[side], fill=col, font=rt.bold)
            for q, name in enumerate(("T1", "T2", "I", "M", "R", "P")):
                cx = u + 38 + 30 * q
                color = "#65E3BD" if hand[q] else "#233247"
                draw.rounded_rectangle(
                    (cx - 13, y + 14, cx + 13, y + 43), radius=4, fill=color
                )
                draw.text(
                    (cx, y + 29),
                    name,
                    anchor="mm",
                    font=rt.mono,
                    fill="#071f1b" if hand[q] else "#9FAFC0",
                )

    panel.height = 50
    render(output, scenes(), step=step, show_goal=True, panel=panel)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("control")
    p.add_argument("main")
    p.add_argument("var", type=int, choices=range(5))
    p.add_argument("--step", type=int, default=5, choices=(1, 2, 5))
    args = p.parse_args()
    base = Path("outputs/eval")
    render_pair(
        Path("outputs/films") / (args.name + ".mp4"),
        base / args.control,
        base / args.main,
        args.var,
        args.step,
    )
