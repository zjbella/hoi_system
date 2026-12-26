"""Build two-way distinguishable contact tasks using only reconstructed demonstrations."""

from pathlib import Path
import os
import hashlib
import json
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

root = Path(__file__).resolve().parents[1]
rollout = bool(os.environ.get("HOI_ROLLOUT_DIR"))
out = Path(os.environ["HOI_ROLLOUT_DIR"]) if rollout else root / "outputs"
bank = out / ("bank.npz" if rollout else "generated_motion_novel_reconstruct.npz")
motion = (
    Path(os.environ["HOI_ARCHIVE"])
    if rollout
    else root / "data/smalltable_42clip_var5.npz"
)
obj = root / "data/objects/smalltable"
b = np.load(bank)
d = np.load(motion)
assert str(b["mode"]) == ("rollout_exact" if rollout else "reconstruct")
with motion.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == str(b["motion_sha256"])
family = np.array([str(x).rsplit("_v", 1)[0] for x in b["motion_names"]])
n = len(family)
host = np.arange(n)
assert np.array_equal(host, b["reference_indices"])
t = b["reference_window_start"] + 9 * int(b["reference_frame_stride"])
offset = np.cumsum(d["motion_lengths"]) - d["motion_lengths"]
ix = offset + t
names = list(b["body_names"])
finger = [names.index(x) for x in b["contact_body_names"]]
label = d["contact_label"][:, finger].reshape(-1, 2, 6) > 0
active = label[ix].any(-1)
assert active.any(1).all()
r = Rotation.from_quat(d["object_quat_w"][:, [1, 2, 3, 0]]).as_matrix()
pos = (d["body_pos_w"] - d["object_pos_w"][:, None]) @ r
window = ix[:, None] + np.arange(-10, 21)
fp = pos[:, finger].reshape(-1, 2, 6, 3)
assert (
    np.max(np.linalg.norm(fp[ix] - b["contact_pos_obj"].reshape(n, 2, 6, 3), axis=-1))
    < 0.001
)
p = b["contact_pos_obj"].reshape(n, 2, 6, 3)
mean = (p * label[ix, ..., None]).sum(2) / label[ix].sum(2, keepdims=True).clip(min=1)
surface = np.load(obj / "surface.npy")
cent = surface[cKDTree(surface).query(mean)[1]]
# Rotate the same hand and shoulder together. Never swap left and right under yaw.
rot = (
    Rotation.from_euler("z", [[0], [90], [180], [270]], degrees=True)
    .as_matrix()
    .transpose(0, 2, 1)
)
mesh = trimesh.load(obj / "smalltable.obj", force="mesh")
raw = cent[None] @ rot[:, None]
nearest, dist, _ = trimesh.proximity.closest_point_naive(mesh, raw.reshape(-1, 3))
center = nearest.reshape(raw.shape) * active[None, :, :, None]
center[0] = cent * active[:, :, None]
shoulders = pos[ix][
    :, [names.index(s + "_shoulder_pitch_link") for s in ("left", "right")]
]
body = pos[ix][
    :,
    [names.index("pelvis"), names.index("torso_link")]
    + [names.index(s + "_shoulder_pitch_link") for s in ("left", "right")],
]
parts = body[None] @ rot[:, None]
err = np.linalg.norm(body[None, :, None] - parts[:, None], axis=-1).mean(-1)
turn = err.argmin(0)
i, j = np.indices((n, n))
score = err[turn, i, j]
target = center[turn, j]
reach = (np.linalg.norm(shoulders[:, None] - target, axis=-1) * active[None]).max(-1)
same = (active[:, None] == active[None]).all(-1)
split = (np.linalg.norm(center[0, :, None] - target, axis=-1) * active[:, None]).max(-1)
valid = (
    (family[:, None] != family[None])
    & (reach <= 0.70)
    & (~same | (split > 0.16))
    & (score < 0.36)
)


def fit(a, angle, goal, hands):
    w = window[a]
    touch = label[w]
    pts = fp[w] @ rot[angle, None, None]
    region = np.linalg.norm(pts - goal[:, None, :, None], axis=-1) <= 0.08
    step = ((touch & region).any(-1) | ~hands[:, None]).all(-1) & (
        touch.any(-1) == hands[:, None]
    ).all(-1)
    return (step[:, 2:] & step[:, 1:-1] & step[:, :-2]).any(1)


assert fit(host, np.zeros(n, int), center[0], active).all()
for ids in np.array_split(np.argwhere(valid), 80):
    a, k = ids.T
    q = turn[a, k]
    valid[a, k] &= (
        fit(k, q, target[a, k], active[k])
        & ~fit(a, q * 0, target[a, k], active[k])
        & ~fit(k, q, center[0, a], active[a])
    )
print("valid", valid.sum(1).min(), np.where(~valid.any(1))[0])
held = np.isin(family, np.unique(family)[::5])
# One evaluation donor and up to 12 training donors per host. Prefer different families.
choices = []
for h in host:
    order = sorted(
        np.flatnonzero(valid[h]), key=lambda k: score[h, k] + 0.15 * reach[h, k]
    )
    order = list({family[k]: k for k in reversed(order)}.values())[::-1]
    order.sort(key=lambda k: score[h, k] + 0.15 * reach[h, k])
    prefer = [k for k in order if same[h, k] == (h % 4 != 0)]
    if rollout:
        # Do not relax reach, heading or distinguishability for isolated poses.
        prefer = [k for k in order if active[h].sum() == active[k].sum()]
        available = [k for k in prefer if b["family"][k] % 5 > 1]
        test = prefer[0] if prefer else h
        pool = [k for k in available if not held[h] or family[k] != family[test]][:12]
        choices.append([test] + pool + [-1] * (12 - len(pool)))
        continue
    test = (prefer or order)[0]
    options = [k for k in order if not held[h] or family[k] != family[test]]
    assert options, h
    pool = [k for k in options if same[h, k]][:6] + [
        k for k in options if not same[h, k]
    ][:6]
    choices.append([test] + pool + [-1] * (12 - len(pool)))
# Hold out donor families jointly for all variants of each held host.
# Otherwise a sibling A_v1 can train on the same B reserved for A_v0.
for f in [] if rollout else np.unique(family[held]):
    members = np.flatnonzero(family == f)
    forbidden = {family[choices[a][0]] for a in members}
    for a in members:
        remaining = [k for k in choices[a][1:] if k >= 0 and family[k] not in forbidden]
        if not remaining:
            remaining = [
                k for k in np.flatnonzero(valid[a]) if family[k] not in forbidden
            ][:12]
        assert remaining, (f, a)
        choices[a] = [choices[a][0]] + remaining + [-1] * (12 - len(remaining))
ids = np.array(choices)
k = ids[:, 0]
q = turn[host, k]
z = ids.clip(min=0)
# Reconstruct every path in its own time-varying table frame, then rotate into A.
seq = b["body_pos_w_seq"][:, :, finger] - b["object_pos_w_seq"][:, :, None]
quat = b["object_quat_w_seq"][..., [1, 2, 3, 0]]
seq = seq @ Rotation.from_quat(quat.reshape(-1, 4)).as_matrix().reshape(n, 10, 3, 3)
assert np.max(np.linalg.norm(seq[:, -1] - p.reshape(n, 12, 3), axis=-1)) < 0.001
path = seq.reshape(n, 10, 2, 6, 3).mean(3)
with bank.open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()
np.savez_compressed(
    out / "reference_pairs.tmp.npz",
    bank_sha=digest,
    donors=ids,
    turn=turn[host[:, None], z],
    center=center,
    active=active,
    rot=rot,
    path=path,
    event=t,
    held=held,
    family=np.unique(family, return_inverse=True)[1],
    has_alternative=k != host,
)
(out / "reference_pairs.tmp.npz").replace(out / "reference_pairs.npz")
report = dict(
    hosts=n,
    native_only=np.flatnonzero(k == host).tolist(),
    train_without_donor=np.flatnonzero(
        (ids[:, 1] < 0) & (np.unique(family, return_inverse=True)[1] % 5 > 1)
    ).tolist(),
    train_pairs=int((ids[:, 1:] >= 0).sum()),
    reserved=int(held.sum()),
    changed_hand=int((~same[host, k]).sum()),
    turns=np.bincount(q, minlength=4).tolist(),
    before_cm=float(np.median(err[0, host, k]) * 100),
    above30cm=int((score[host, k] > 0.30).sum()),
    max_cm=float(score[host, k].max() * 100),
    after_cm=float(np.median(score[host, k]) * 100),
    p90_cm=float(np.percentile(score[host, k], 90) * 100),
    max_surface_projection_cm=float(
        np.max(dist.reshape(4, n, 2)[q, k] * active[k]) * 100
    ),
    max_reach_cm=float(reach[host, k].max() * 100),
)
print(report)
(out / "reference_audit.json").write_text(json.dumps(report, indent=2))
