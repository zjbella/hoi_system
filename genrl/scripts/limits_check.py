"""Recheck the edited hand requests with all joints projected into MJCF range."""

import numpy as np
import torch
import json
from masked_hand_flow import Kinematics, GEN, HOI

fk = Kinematics(
    dict(np.load(HOI / "outputs/generated_motion_novel_reconstruct.npz")), "cpu"
)
data = GEN / "outputs/hand_partial"
rows = []
for f in data.glob("batch_*.npz"):
    b = dict(np.load(f))
    for name in ("frozen", "masked", "dflow"):
        x = torch.tensor(b[name])
        q = x[..., :53]
        lo, hi = fk.limits.unbind(-1)
        clipped = q.clamp(lo, hi)
        excess = (q - clipped).abs().amax((1, 2))
        x[..., :53] = clipped
        centers = torch.tensor(b["center"])
        pos = fk(x[:, -1]).view(-1, 2, 6, 3)
        gap = (pos - centers[:, :, None]).norm(dim=-1).amin(-1)
        for i, host in enumerate(b["host"]):
            g = gap[i][b["active"][i]]
            rows.append(
                dict(
                    host=int(host),
                    donor=int(b["donor"][i]),
                    method=name,
                    excess_deg=float(excess[i].rad2deg()),
                    err_cm=float(g.mean() * 100),
                    hit=bool(g.max() <= 0.08),
                )
            )
for method in ["frozen", "masked", "dflow"]:
    for cross in (False, True):
        a = [
            x
            for x in rows
            if x["method"] == method and (x["host"] != x["donor"]) == cross
        ]
        print(
            method,
            cross,
            len(a),
            sum(x["hit"] for x in a),
            round(np.median([x["err_cm"] for x in a]), 3),
            sum(x["excess_deg"] > 1 for x in a),
        )
(data / "limits_check.json").write_text(json.dumps(rows))
