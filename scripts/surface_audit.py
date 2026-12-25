"""Offline replay of the training contact term. Exclude every frame after first termination."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from grasp_audit import load, local, longest, read
from opposition import loaded_surface


def evaluate(folder):
    _, ref, start, sizes, pairs, tips, labels, boxes, _ = load()
    z = read(folder / "native.trace.npz")
    assert np.array_equal(z["host"], np.arange(len(start))) and not np.any(
        z["start_frame"]
    )
    initial = read(folder / "alignment_runtime.npz")
    rows = []
    for i, lim in enumerate(initial["goal"]):
        t = np.arange(1, lim + 1)
        a = start[i] + t
        live = t <= z["length"][i]
        p = torch.as_tensor(local(tips[a], ref[a]))
        lab = torch.as_tensor(labels[a]).view(-1, 2, 6)
        f = torch.as_tensor(z["force"][:lim, i]).float().view(-1, 2, 6)
        f[~live] = 0
        pat = torch.as_tensor(z["patch"][:lim, i]).float().view(-1, 2, 6, 3)
        reward, valid, want, closed = loaded_surface(p, lab, f, pat, boxes, audit=True)
        assert not reward[(f <= 1).all((1, 2))].any()
        cue = pairs["active"][i]
        annotated = lab.any(-1).numpy()

        def all_cue(mask):
            return mask[:, cue].all(1)

        needed = all_cue(want.numpy())
        approved = all_cue(closed.numpy())
        touching = all_cue((f > 1).any(-1).numpy())
        correct = all_cue(valid.any(-1).numpy())
        window = (t >= z["clock"][i] - 10) & (t <= z["clock"][i] + 60)
        moved = (
            np.linalg.norm(
                z["state"][1 : lim + 1, i, 60:63] - z["state"][0, i, 60:63], axis=-1
            )
            >= 0.2
        )
        supported = (
            np.convolve(
                (approved & window).astype(int), np.ones(3, dtype=int), mode="full"
            )[:lim]
            >= 3
        )
        row = dict(
            id=i,
            hands=int(cue.sum()),
            ref_opposition=longest(needed & window),
            loaded=longest(touching & window),
            qualified=longest(correct & window),
            opposed=longest(approved & window),
            opposed_then_move=int(
                bool((np.maximum.accumulate(supported) & moved & live).any())
            ),
            score=float(reward.sum() / max(1, annotated.any(1).sum())),
        )
        rows.append(row)
    with (folder / "surface.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    result = {}
    for hands in [1, 2]:
        s = [r for r in rows if r["hands"] == hands]
        result[hands] = dict(
            n=len(s),
            **{
                k: sum(int(r[k] >= 3) for r in s)
                for k in ("loaded", "qualified", "ref_opposition", "opposed")
            },
            moved_after_opposition=sum(r["opposed_then_move"] for r in s),
        )
    print(result)
    (folder / "surface.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
