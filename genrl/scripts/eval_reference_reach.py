"""Kinematic upper-body reachability test only, never consumed by PPO."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import trimesh

from genrl.contact.flow import stance_channels
from genrl.contact.geometry import Kinematics, correct_pose
from genrl.contact.metrics import score
from genrl.viz.render import expand_time

p = argparse.ArgumentParser()
p.add_argument("--hoi", type=Path, required=True)
p.add_argument("--pairs", type=Path, required=True)
p.add_argument("--dest", type=Path, required=True)
args = p.parse_args()
args.dest.mkdir(exist_ok=True)
torch.set_num_threads(4)
z = np.load(args.pairs)
b = np.load(args.hoi / "outputs/generated_motion_novel_reconstruct.npz")

with (args.hoi / "outputs/generated_motion_novel_reconstruct.npz").open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == str(z["bank_sha"])
fk = Kinematics(b, "cpu")
gpu = Kinematics(b, "cuda")
mesh = trimesh.load(args.hoi / "data/objects/smalltable/smalltable.obj", force="mesh")
bounds = torch.tensor(
    np.stack([part.bounds for part in mesh.split(only_watertight=False)]),
    dtype=torch.float32,
)
a = b["generated_features"]
k = z["donors"][:, 0]
q = z["turn"][:, 0]
active = z["active"][k]
center = z["center"][q, k].astype("f")
x = torch.as_tensor(a, device="cuda")
fixed = stance_channels(fk.names, "cpu")[:53].numpy()
# Do not edit lower-body coordinates. Fade the upper-body correction in over 0.9s.
corrected = (
    correct_pose(
        x,
        torch.as_tensor(center, device="cuda"),
        torch.as_tensor(active, device="cuda"),
        gpu,
        bounds.cuda(),
    )
    .cpu()
    .numpy()
)
y = a.copy()
weight = (1 - np.cos(np.linspace(0, np.pi, 10))) / 2
y[:, :, :53] += (corrected[:, :, :53] - a[:, :, :53]) * weight[None, :, None] * (~fixed)
assert np.array_equal(y[:, 0], a[:, 0]) and np.array_equal(y[:, :, 53:], a[:, :, 53:])
assert np.array_equal(y[:, :, :53][:, :, fixed], a[:, :, :53][:, :, fixed])


def measure(src, region, hand):
    frames = expand_time(src, 10, 50)
    values = [
        score(frames[i : i + 10], region[i : i + 10], hand[i : i + 10], fk, bounds)
        for i in range(0, len(src), 10)
    ]
    return [np.concatenate(column) for column in zip(*values)]


a_region = z["center"][0].astype("f")
a_hand = z["active"]
cases = {}
report = {}
for name, src, region, hand in [
    ("source_A", a, a_region, a_hand),
    ("source_B", a, center, active),
    ("edited_B", y, center, active),
    ("edited_A", y, a_region, a_hand),
]:
    gap, depth, clear, ok = measure(src, region, hand)
    cases[name] = {"gap": gap, "depth": depth, "clear": clear, "ok": ok}
    report[name] = {
        "reached": int((gap <= 0.08).sum()),
        "screened": int(ok.sum()),
        "median_cm": float(np.median(gap) * 100),
    }
mask = cases["edited_B"]["ok"] & (cases["edited_A"]["gap"] > 0.08)
report["different_region_and_pass"] = int((mask & (active == a_hand).all(1)).sum())
report["n"] = len(k)
report["held_pass"] = int((cases["edited_B"]["ok"] & z["held"]).sum())
np.savez_compressed(
    args.dest / "reach.npz",
    motion=y,
    center=center,
    active=active,
    donor=k,
    turn=q,
    ok=cases["edited_B"]["ok"],
    gap=cases["edited_B"]["gap"],
)
(args.dest / "reach.json").write_text(json.dumps(report, indent=2))
print(report)
