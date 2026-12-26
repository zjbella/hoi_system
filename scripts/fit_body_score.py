"""Conditional denoising score matching on five frames over 400ms. CPU fit."""

import torch as t
import numpy as np
import yaml
from pathlib import Path
import os
from torch import nn

t.manual_seed(43)
t.set_num_threads(4)
out = Path(os.environ.get("HOI_ROLLOUT_DIR", "outputs"))
motion = (
    Path(os.environ["HOI_ARCHIVE"])
    if "HOI_ROLLOUT_DIR" in os.environ
    else Path("data/smalltable_42clip_var5.npz")
)
meta = yaml.safe_load((motion.parent / "meta.yaml").read_text())
z = np.load(motion)
pairs = np.load(out / "reference_pairs.npz")
b = meta["body_names"]
names = meta["joint_names"]
q = t.tensor(z["joint_pos"]).float()
pos = t.tensor(z["body_pos_w"]).float()
obj = t.tensor(z["object_pos_w"]).float()
root = pos[:, b.index("pelvis")]
feet = (
    pos[:, [b.index(s + "_ankle_roll_link") for s in ("left", "right")], 2]
    - root[:, 2:3]
)
# Frame invariant horizontal distance, vertical offset and bilateral foot heights
f = t.cat(
    [q, (root - obj)[:, :2].norm(dim=1, keepdim=True), (root - obj)[:, 2:], feet], 1
)
family = pairs["family"] if "family" in pairs else np.arange(len(pairs["held"])) // 5
train = (~pairs["held"]) & (family % 5 > 1)
valid = t.from_numpy(np.repeat(train, z["motion_lengths"].astype(int)))
mu = f[valid].mean(0)
sd = f[valid].std(0).clamp_min(0.09)
f = (f - mu) / sd
X = []
C = []
offset = 0
for i, length in enumerate(z["motion_lengths"]):
    length = int(length)
    if train[i]:
        ids = t.arange(20, length)
        X.append(f[offset + ids[:, None] - t.tensor([20, 15, 10, 5, 0])].flatten(1))
        rel = ids - int(pairs["event"][i])
        hand = t.as_tensor(pairs["active"][i]).float().expand(len(ids), 2)
        C.append(
            t.cat(
                (hand, ((rel < -10).float())[:, None], ((rel > 20).float())[:, None]), 1
            )
        )
    offset += length
x = t.cat(X)
c = t.cat(C)
w = x.shape[1]
net = nn.Sequential(
    nn.Linear(w + 5, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, w)
)
opt = t.optim.AdamW(net.parameters(), lr=0.001)
for step in range(4500):
    i = t.randint(len(x), (256,))
    s = t.rand(256, 1) * 0.7 + 0.15
    eps = t.randn_like(x[i])
    noisy = (1 - s * s).sqrt() * x[i] + s * eps
    pred = net(t.cat((noisy, c[i], s), 1))
    loss = (pred - eps).square().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 500 == 0:
        print(step, float(loss.detach()), flush=True)
assert t.isfinite(loss)
weights = t.zeros(len(mu))
for ids in [
    [i for i, n in enumerate(names) if any(k in n for k in group)]
    for group in [
        ("hip", "knee", "ankle"),
        ("waist",),
        ("shoulder", "elbow"),
        ("wrist",),
    ]
] + [
    [
        i
        for i, n in enumerate(names)
        if any(k in n for k in ("thumb", "index", "middle", "ring", "pinky"))
    ],
    list(range(len(names), len(mu))),
]:
    weights[ids] = 1 / (6 * len(ids))
t.save(
    dict(names=names, mu=mu, sd=sd, weights=weights, state=net.state_dict()),
    out / "body.pt",
)
