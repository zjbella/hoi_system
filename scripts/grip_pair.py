"""Compare matched native reviews, keeping truncated releases out of the denominator."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from genrl.contact.geometry import Kinematics
from propose import R, six


def aperture(pos):
    """Distance between thumb distal and the centroid of four other link origins."""
    return 1000 * np.linalg.norm(pos[..., 1, :] - pos[..., 2:, :].mean(-2), axis=-1)


def compare(paths):
    b = dict(np.load("outputs/rollout4/inputs/bank.npz"))
    raw = np.load("../weave24/newrl/data/weave/smalltable_rollout.npz")
    lengths = raw["motion_lengths"]
    start = lengths.cumsum() - lengths
    np.testing.assert_array_equal(raw["motion_names"], b["motion_names"])
    with open(paths[0] / "thumb.csv") as f:
        rows = [r for r in csv.DictReader(f) if int(r["reference_up"])]
    host = np.array([int(r["host"]) for r in rows])
    hand = np.array([int(r["hand"] == "R") for r in rows])
    links = hand[:, None] * 6 + np.arange(6)
    body = np.array([list(b["body_names"]).index(n) for n in b["contact_body_names"]])
    flags = raw["contact_label"][:, body] > 0
    labels = [
        flags[start[i] : start[i] + lengths[i], l].any(-1).nonzero()[0]
        for i, l in zip(host, links)
    ]
    first = np.array([t[0] for t in labels])
    last = np.array([t[-1] for t in labels])
    tick = first[:, None] + np.arange(-10, 0)
    assert tick.min() > 0
    ref = raw["body_pos_w"][
        (start[host, None] + tick)[:, :, None], body[links][:, None, :]
    ]
    refgap = aperture(ref)
    fk = Kinematics(b, "cpu")
    tapes = [dict(np.load(d / "native.trace.npz")) for d in paths]
    for z, d in zip(tapes, paths):
        assert not z["start_frame"].any()
        np.testing.assert_array_equal(z["names"], b["joint_names"])
        for k in ["goal", "clock", "host"]:
            np.testing.assert_allclose(tapes[0][k], z[k], atol=1e-4)
        np.testing.assert_allclose(tapes[0]["state"][0], z["state"][0], atol=1e-4)
        a = np.load(d / "alignment_runtime.npz")
        for k in ["mass", "inertia", "table_material", "robot_material"]:
            np.testing.assert_allclose(
                np.load(paths[0] / "alignment_runtime.npz")[k], a[k], atol=1e-5
            )
    alive = np.stack([z["length"][host] for z in tapes]).min(0)
    pre = alive >= first
    release = alive >= last + 15
    out = {
        "single_thumb_up": len(rows),
        "pre_n": int(pre.sum()),
        "release_n": int(release.sum()),
        "reference_gap_mm": round(float(np.median(refgap[pre].mean(1))), 2),
    }
    for d, z in zip(paths, tapes):
        v = z["state"][tick[pre], host[pre, None]]
        x = np.concatenate(
            [
                v[:, :, 7:60],
                v[:, :, :3],
                six(R(v[:, :, 3:7])),
                v[:, :, 60:63],
                six(R(v[:, :, 63:67])),
            ],
            -1,
        )
        act = fk(torch.tensor(x, dtype=torch.float32)).numpy()
        gap = aperture(np.take_along_axis(act, links[pre, None, :, None], 2))
        diff = (gap - refgap[pre]).mean(1)
        # At 50 Hz, steps last+11 through last+15 inclusive are ticks last+10:last+15 in force.
        late = last[release, None] + np.arange(10, 15)
        force = z["force"][
            late[:, :, None], host[release, None, None], links[release, None, :]
        ]
        result = json.loads((d / "report.json").read_text())
        thumb = json.loads((d / "thumb.json").read_text())
        out[d.name] = dict(
            median_gap_mm=round(float(np.median(gap.mean(1))), 2),
            median_pre_error_mm=round(float(np.median(diff)), 2),
            pre_closed_20mm=int((diff < -20).sum()),
            late_continuous_load=int((force > 1).any(-1).all(-1).sum())
            if release.any()
            else None,
            top_bottom=thumb["all"]["top_bottom_patches"],
            single_goal=result["one_hand"]["goal"],
            single_count=result["one_hand"]["n"],
            goal=result["all"]["goal"],
            count=result["all"]["n"],
            **json.loads((d / "duration.json").read_text()),
        )
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("paths", type=Path, nargs="+")
    p = a.parse_args()
    torch.set_num_threads(2)
    out = compare(p.paths)
    report = json.dumps(out, indent=2)
    print(report)
    (p.paths[-1] / "paired_grip.json").write_text(report)
