"""Check both hands' palm normals against the actual G1 MJCF and mirror targets."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from genrl.contact.geometry import Kinematics
from palm_pool import compile_target

from hoi_geometry.palm import BASE_NAMES, align, descriptor, shaping

p = np.load(sys.argv[1])
tiny = {k: p[k][:64] for k in ["center", "detail", "clip"]}
names = np.load("configs/links.npz")
hand = compile_target(tiny, names)
m = Kinematics(names, "cpu").model
data = mujoco.MjData(m)
for i, x in enumerate(tiny["clip"][:, 9]):
    data.qpos[:3] = x[53:56]

    def mat(v):
        return np.stack([v[:3], v[3:], np.cross(v[:3], v[3:])], axis=1)

    data.qpos[3:7] = Rotation.from_matrix(mat(x[56:62])).as_quat()[[3, 0, 1, 2]]
    for name, value in zip(names["joint_names"], x):
        data.qpos[m.joint(str(name)).qposadr[0]] = value
    mujoco.mj_forward(m, data)
    truth = np.stack(
        [-data.body(s + "_hand_base_link").xmat.reshape(3, 3)[:, 0] for s in ("L", "R")]
    ) @ mat(x[65:71])
    np.testing.assert_allclose(hand[i, :, :3], truth, atol=0.002)
bank = np.load("outputs/rollout4/inputs/bank.npz")
pairs = np.load("outputs/rollout4/inputs/reference_pairs.npz")
idx = [bank["body_names"].tolist().index(k) for k in BASE_NAMES]
b = bank["body_pos_w_seq"][:, -1, idx] - bank["object_pos_w_seq"][:, -1, None, :]
b = b @ Rotation.from_quat(bank["object_quat_w_seq"][:, -1, [1, 2, 3, 0]]).as_matrix()
base = torch.tensor(b, dtype=torch.float32).reshape(-1, 2, 3, 3)
digit = torch.tensor(bank["contact_pos_obj"]).reshape(-1, 2, 6, 3)
center = torch.tensor(pairs["center"]).float()
rot = torch.tensor(pairs["rot"]).float()
n = len(base)
aligned = align(base, digit, center, rot, True).view(4, 2, n, 2, 9)
original = descriptor(base, digit, center[0])
torch.testing.assert_close(aligned[0, 0], original)
flip = torch.tensor([1.0, -1.0, 1.0])
mirrored = descriptor(
    base.flip(1) * flip, digit.flip(1) * flip, center[0].flip(1) * flip
)
torch.testing.assert_close(aligned[0, 1], mirrored)
# The 4 centers are independently projected back onto the real surface
# (slightly rectangular). Only the absolute thumb position rotates rigidly.
absolute = aligned[:, 0].clone()
absolute[..., 3:6] += center
reference = original.clone()
reference[..., 3:6] += center[0]
torch.testing.assert_close(
    absolute, (reference.reshape(1, n, -1, 3) @ rot[:, None]).reshape(4, n, 2, 9)
)
on = torch.ones(n, 2, dtype=torch.bool)
tick = torch.zeros(n)
assert (shaping(original, original, on, tick, ~on) == 0).all()
assert (
    shaping(original, original, on, tick, on)
    > shaping(-original, original, on, tick, on)
).all()
print("PASS: MJCF, paired hand swap, bank rotations, no-force gating", n)
