"""Conservative geometric screen, separate from dynamics or policy control."""

import json
import sys

import numpy as np
import torch
import trimesh

from masked_hand_flow import GEN, HOI, Kinematics

volume = trimesh.load(
    HOI / "data/objects/smalltable/smalltable.obj", force="mesh"
).split(only_watertight=False)
bounds = torch.tensor(np.stack([v.bounds for v in volume]), dtype=torch.float32)
center = bounds.mean(1)
half = (bounds[:, 1] - bounds[:, 0]) / 2


def depth(p):
    return (
        (half - (p[..., None, :] - center).abs())
        .amin(-1)
        .amax((-1, -2, -3))
        .clamp_min(0)
    )


fk = Kinematics(
    dict(np.load(HOI / "outputs/generated_motion_novel_reconstruct.npz")), "cpu"
)
for tag in sys.argv[1:] or ["hand_partial", "hand_clearance", "hand_projected"]:
    folder = GEN / "outputs" / tag
    rows = []
    for path in sorted(folder.glob("batch_*.npz")):
        b = dict(np.load(path))
        q = torch.tensor(b["dflow"])
        fingers, forearm, palm = fk(q, True)
        gap = (
            (
                fingers[:, -1].reshape(-1, 2, 6, 3)
                - torch.tensor(b["center"])[:, :, None]
            )
            .norm(dim=-1)
            .amin(2)
        )
        overlap = torch.maximum(depth(forearm), depth(palm))
        for i, host in enumerate(b["host"]):
            match = gap[i][b["active"][i]]
            rows.append(
                {
                    "host": int(host),
                    "donor": int(b["donor"][i]),
                    "hit": bool(match.max() <= 0.08),
                    "mean_cm": 100 * float(match.mean()),
                    "depth_mm": 1000 * float(overlap[i]),
                }
            )
    assert len(rows) == 90
    (folder / "overlap.json").write_text(json.dumps(rows))
    for cross in [False, True]:
        r = [v for v in rows if (v["host"] != v["donor"]) == cross]
        print(
            tag,
            cross,
            len(r),
            "hit",
            sum(v["hit"] for v in r),
            "penetrating",
            sum(v["depth_mm"] > 3 for v in r),
            "without",
            sum(v["hit"] and v["depth_mm"] <= 3 for v in r),
            "median cm",
            np.median([v["mean_cm"] for v in r]),
            "host50",
            [v for v in r if v["host"] == 50],
        )
