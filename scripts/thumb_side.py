"""Post-hoc single-hand audit of raw_teacher.sh tapes. No training hooks."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
import trimesh
from genrl.contact.geometry import Kinematics
from propose import R, six


def consecutive(y):
    return (y[:, :-2] & y[:, 1:-1] & y[:, 2:]).any(1)


def audit(
    tape,
    out,
    inputs=Path("outputs/rollout4/inputs"),
    archive=Path("../weave24/newrl/data/weave/smalltable_rollout.npz"),
):
    z = dict(np.load(tape))
    b = dict(np.load(inputs / "bank.npz"))
    a = np.load(archive)
    active = np.load(inputs / "reference_pairs.npz")["active"].astype(bool)
    np.testing.assert_array_equal(a["motion_names"], b["motion_names"])
    np.testing.assert_array_equal(b["joint_names"], z["names"])
    np.testing.assert_array_equal(b["event"], z["clock"])
    np.testing.assert_array_equal(z["host"], np.arange(len(active)))
    assert int(a["fps"].item()) == 50
    if "start_frame" in z:
        assert not z["start_frame"].any()
    start = np.r_[0, a["motion_lengths"].cumsum()[:-1]]
    np.testing.assert_allclose(z["state"][0, :, 7:60], a["joint_pos"][start], atol=1e-5)
    np.testing.assert_allclose(
        z["state"][0, :, 60:63], a["object_pos_w"][start], atol=1e-5
    )
    np.testing.assert_allclose(
        z["state"][0, :, :3], a["body_pos_w"][start, 0], atol=1e-5
    )
    h = np.flatnonzero(active.sum(1) == 1)
    side = active[h].argmax(1)
    assert all("thumb" in name for name in b["contact_body_names"][[0, 1, 6, 7]])
    link = side[:, None, None] * 6 + np.arange(6)[None, None, :]
    tick = b["event"][h, None] + np.arange(25)
    assert tick.min() > 0
    valid = tick < a["motion_lengths"][h, None]
    t = start[h, None] + np.minimum(tick, a["motion_lengths"][h, None] - 1)
    bodies = np.array(
        [list(b["body_names"]).index(name) for name in b["contact_body_names"]]
    )
    ref = (
        a["body_pos_w"][t[:, :, None], bodies[link]] - a["object_pos_w"][t][:, :, None]
    ) @ R(a["object_quat_w"][t])
    live = valid & (tick <= z["length"][h, None])
    i = np.minimum(tick, z["length"][h, None])
    v = z["state"][i, h[:, None]]
    x = np.concatenate(
        [
            v[:, :, 7:60],
            v[:, :, :3],
            six(R(v[:, :, 3:7])),
            v[:, :, 60:63],
            six(R(v[:, :, 63:67])),
        ],
        axis=-1,
    )
    fk = Kinematics(b, "cpu")
    pos = fk(torch.tensor(x, dtype=torch.float32)).numpy()
    act = np.take_along_axis(pos, link[..., None], axis=2)
    # Bounds of the broad plate component in the unscaled smalltable mesh.
    mesh = trimesh.load("data/objects/smalltable/smalltable.obj", force="mesh")
    plate = max(
        mesh.split(only_watertight=False), key=lambda m: m.extents[0] * m.extents[1]
    )
    lo, hi = plate.bounds
    mid = (lo[2] + hi[2]) / 2

    def side_test(p):
        thumb = p[:, :, 1, 2] - mid
        fingers = np.median(p[:, :, 2:, 2], axis=-1) - mid
        return (thumb > 0.010) & (fingers < -0.010), (thumb < -0.010) & (
            fingers > 0.010
        )

    up, _ = side_test(ref)
    au, ad = side_test(act)
    # State[0] is reset; force[0] and patch[0] belong to state[1].
    j = (np.maximum(0, i - 1)[:, :, None], h[:, None, None], link)
    force = z["force"][j] > 1.0
    patch = z["patch"][j]
    top = force[:, :, :2] & (abs(patch[:, :, :2, 2] - hi[2]) <= 0.008)
    below = force[:, :, 2:] & (abs(patch[:, :, 2:, 2] - lo[2]) <= 0.008)
    matched = up & live & au
    masks = dict(
        reference_up=consecutive(up & valid),
        reached_window=live.any(1),
        thumb_up=consecutive(matched),
        thumb_down=consecutive(up & live & ad),
        thumb_and_fingers_loaded=consecutive(
            matched & force[:, :, :2].any(2) & force[:, :, 2:].any(2)
        ),
        top_bottom_patches=consecutive(matched & top.any(2) & below.any(2)),
    )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "thumb.csv").open("w") as fp:
        writer = csv.writer(fp)
        writer.writerow(["host", "motion", "hand", "event", "split", *masks])
        for j, k in enumerate(h):
            writer.writerow(
                [
                    k,
                    b["motion_names"][k],
                    "LR"[side[j]],
                    b["event"][k],
                    int(b["family"][k] % 5),
                    *(int(m[j]) for m in masks.values()),
                ]
            )
    count = {}
    for tag, keep in [
        ("all", np.ones(len(h), bool)),
        ("test", b["family"][h] % 5 == 0),
    ]:
        eligible = keep & masks["reference_up"]
        count[tag] = dict(
            single=int(keep.sum()),
            **{k: int((v & eligible).sum()) for k, v in masks.items()},
        )
    print(count)
    (out / "thumb.json").write_text(json.dumps(count, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument("tape", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    audit(args.tape, args.out)
