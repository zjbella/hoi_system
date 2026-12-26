"""Lossless extraction of actual policy rollouts, without a pretrained decoder."""

from pathlib import Path
import os
import sys
import hashlib
import json
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/hoi1"))
from raw_tracking import rollout_families

root = Path(__file__).resolve().parents[1]
out = Path(os.environ["HOI_ROLLOUT_DIR"]).resolve()
out.mkdir(parents=True, exist_ok=True)
motion = Path(os.environ["HOI_ARCHIVE"]).resolve(strict=True)
assert motion.name == "smalltable_rollout.npz"
meta = yaml.safe_load((motion.parent / "meta.yaml").read_text())
faces = cKDTree(np.load(root / "data/objects/smalltable/surface.npy"))
finger_names = [
    s + "_" + k
    for s in ("L", "R")
    for k in (
        "thumb_intermediate",
        "thumb_distal",
        "index_intermediate",
        "middle_intermediate",
        "ring_intermediate",
        "pinky_intermediate",
    )
]
ids = [meta["body_names"].index(n) for n in finger_names]
z = np.load(motion, allow_pickle=False)
families = rollout_families(motion)
length = z["motion_lengths"].astype(int)
names = z["motion_names"]
start = length.cumsum() - length
n = len(names)
assert int(z["fps"][0]) == 50 and n == len(length)
obj = z["object_pos_w"]
pose = z["body_pos_w"]
quat = z["object_quat_w"]
R = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
rel = ((pose[:, ids] - obj[:, None]) @ R).reshape(-1, 2, 6, 3)
touch = (z["contact_label"][:, ids] > 0).reshape(-1, 2, 6)
hand = touch.any(2)
# Pick the first stable contact configuration. Prefer two hands only when they
# arrive together. Require three consecutive frames on the specified surface.
event = []
onset = []
goal = []
for s, size in zip(start, length):
    t0 = int(hand[s : s + size].any(1).argmax())
    onset.append(t0)
    moved = np.linalg.norm(obj[s : s + size] - obj[s], axis=-1) > 0.20
    best = []
    for t in range(max(t0, 45), min(t0 + 61, size - 21)):
        i = s + t
        active = hand[i]
        if not active.any() or not (hand[i : i + 3] == active).all():
            continue
        center = (rel[i] * touch[i, ..., None]).sum(1) / touch[i].sum(
            1, keepdims=True
        ).clip(min=1)
        center = faces.data[faces.query(center)[1]]
        match = (
            np.linalg.norm(rel[i : i + 3] - center[:, None, :], axis=-1) <= 0.079
        ) & touch[i : i + 3]
        if not match.any(2)[:, active].all():
            continue
        future = np.flatnonzero(
            (np.arange(size) >= t + 20) & hand[s : s + size].any(1) & moved
        )
        if not len(future):
            continue
        merit = 20 * int(active.sum()) + 2 * int(touch[i].sum()) - (t - t0)
        best.append((merit, -t, future[len(future) // 2]))
    if not best:
        raise RuntimeError(f"No contact window for {names[len(event)]}")
    _, negative, g = max(best)
    event.append(-negative)
    goal.append(g)
e = np.array(event, dtype=np.int64)
idx = start + e
knots = idx[:, None] + np.arange(-45, 1, 5)[None, :]
assert (knots[:, 0] >= start).all()
body_quat = z["body_quat_w"]
finger_rot = Rotation.from_quat(
    body_quat[idx][:, ids][..., [1, 2, 3, 0]].reshape(-1, 4)
)
local = (
    Rotation.from_matrix(np.repeat(R[idx].transpose(0, 2, 1), len(ids), 0)) * finger_rot
)
root_idx = meta["body_names"].index("pelvis")
digest = hashlib.file_digest(motion.open("rb"), "sha256").hexdigest()
values = dict(
    mode="rollout_exact",
    motion_sha256=digest,
    motion_names=names,
    reference_indices=np.arange(n),
    reference_window_start=e - 45,
    reference_window_end=e,
    reference_frame_stride=5,
    body_names=meta["body_names"],
    joint_names=meta["joint_names"],
    contact_body_names=finger_names,
    contact_mask=touch[idx].reshape(n, 12).astype("f"),
    contact_pos_obj=rel[idx].reshape(n, 12, 3).astype("f"),
    contact_quat_obj=local.as_quat()[:, [3, 0, 1, 2]].reshape(n, 12, 4).astype("f"),
    precontact_pos_obj=rel[idx - 5].reshape(n, 12, 3).astype("f"),
    approach_vel_obj=((rel[idx] - rel[idx - 5]) * 10).reshape(n, 12, 3).astype("f"),
    onset=onset,
    event=e,
    eval_goal=goal,
    family=families,
)
for key, v in dict(
    joint_pos=z["joint_pos"],
    root_pos_w=pose[:, root_idx],
    root_quat_w=body_quat[:, root_idx],
    object_pos_w=obj,
    object_quat_w=quat,
    body_pos_w=pose,
    body_lin_vel_w=z["body_lin_vel_w"],
).items():
    values[key + "_seq"] = v[knots]
    values[key] = v[idx]
    assert np.isfinite(values[key + "_seq"]).all()
np.savez_compressed(out / "bank.tmp.npz", **values)
(out / "bank.tmp.npz").replace(out / "bank.npz")
(out / "reference_events.json").write_text(
    json.dumps(dict(zip(names.tolist(), event)), indent=2)
)
stats = dict(
    motion=str(motion),
    motion_sha256=digest,
    clips=n,
    frames=int(length.sum()),
    train=int((families % 5 > 1).sum()),
    test=int((families % 5 == 0).sum()),
    validation=int((families % 5 == 1).sum()),
    dual=int(hand[idx].all(1).sum()),
    mean_delay=float((e - onset).mean()),
    max_delay=int((e - onset).max()),
)
(out / "archive.json").write_text(json.dumps(stats, indent=2))
print(stats)
