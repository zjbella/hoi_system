"""Offline diagnostics. A pass checks geometry only, never contact forces."""

import numpy as np
import torch
import trimesh

from genrl.contact.flow import stance_channels, surface_gap
from genrl.contact.geometry import Kinematics, correct_pose
from genrl.data.segments import position_velocity_consistency, rot6d_gram_error
from genrl.viz.render import _rot6d_to_matrix as rotation


def relative_pose(x):
    obj = rotation(x[..., 65:71])
    p = ((x[..., 53:56] - x[..., 62:65])[..., None, :] @ obj).squeeze(-2)
    front = (obj.swapaxes(-1, -2) @ rotation(x[..., 56:62]))[..., 0]
    return p[..., :2], np.arctan2(front[..., 1], front[..., 0])


def errors(x, source):
    p, yaw = relative_pose(x)
    ref, angle = relative_pose(source)
    return np.linalg.norm(p - ref, axis=-1), np.rad2deg(
        np.abs(np.angle(np.exp(1j * (yaw - angle))))
    )


def score(x, center, active, fk, bounds):
    fingers, arms, hands = fk(torch.as_tensor(x), True)
    pos = fingers[:, -1].reshape(-1, 2, 6, 3)
    gap = (pos - torch.as_tensor(center)[:, :, None]).norm(dim=-1).amin(-1)
    mid, half = bounds.mean(1), (bounds[:, 1] - bounds[:, 0]) / 2
    depth = (-surface_gap(torch.cat((arms, hands), dim=-2), mid, half)).relu().amax(1)
    idle = surface_gap(pos, mid, half)
    worst = (gap * torch.as_tensor(active)).amax(1)
    clear = ((idle >= 0.015) | torch.as_tensor(active)).all(1)
    passed = (worst <= 0.08) & (depth <= 0.003) & clear
    return worst.numpy(), depth.numpy(), clear.numpy(), passed.numpy()


def evaluate(b, groups, mesh, *, ablate=False):
    torch.set_num_threads(4)
    fk = Kinematics(b, "cpu")
    parts = trimesh.load(mesh, force="mesh").split(only_watertight=False)
    bounds = torch.tensor(np.stack([p.bounds for p in parts]), dtype=torch.float32)
    leg = stance_channels(fk.names, "cpu")[:53].numpy()
    ref = b["generated_features"]
    report, cards = {}, {}
    pairs = []
    for mode, z in groups.items():
        ids = np.flatnonzero(z["held"])
        pairs.append(np.stack([z["host"][ids], z["donor"][ids]], axis=-1))
        for task, idx in [("own", ids[::2]), ("cross", ids[1::2])]:
            a, k = z["host"][idx], z["donor"][idx]
            src = ref[a]
            variants = ["source", "donor", "frozen", "masked", "dflow", "final"]
            if ablate and mode == "stance" and task == "cross":
                variants.extend(["masked_corrected", "source_corrected"])
            for key in variants:
                if key == "donor" and task == "own":
                    continue
                base = key.removesuffix("_corrected")
                if base == "source":
                    x = src
                elif base == "donor":
                    x = ref[k]
                else:
                    x = z[base][idx]
                if base != key:
                    # Same upper-body optimizer, no noise guidance. Source uses
                    # A in its original object frame and has access to A's future.
                    x = correct_pose(
                        torch.as_tensor(x),
                        torch.as_tensor(z["center"][idx]),
                        torch.as_tensor(z["active"][idx]),
                        fk,
                        bounds,
                    ).numpy()
                gap, depth, clear, passed = score(
                    x, z["center"][idx], z["active"][idx], fk, bounds
                )
                if key == "final" and not np.array_equal(passed, z["valid"][idx]):
                    raise ValueError("GPU and CPU screens differ")
                xy, angle = errors(x[:, -1], src[:, -1])
                row = {
                    "n": len(a),
                    "reached": int((gap <= 0.08).sum()),
                    "screened": int(passed.sum()),
                    "median_cm": float(np.median(gap) * 100),
                    "p90_cm": float(np.percentile(gap, 90) * 100),
                    "penetration_gt3mm": int((depth > 0.003).sum()),
                    "idle_too_close": int((~clear).sum()),
                    "pelvis_xy_cm": float(np.median(xy) * 100),
                    "pelvis_yaw_deg": float(np.median(angle)),
                    "max_start_diff": float(abs(x[:, 0] - src[:, 0]).max()),
                    "max_leg_diff_rad": float(
                        abs(x[:, :, :53][:, :, leg] - src[:, :, :53][:, :, leg]).max()
                    ),
                    "joint_second_diff_rad": float(
                        abs(np.diff(x[:, :, :53], 2, axis=1)).mean()
                    ),
                    "consistency": position_velocity_consistency(x, 10),
                }
                if key == "final":
                    raw = x.copy()
                    raw[..., 56:62] = z["raw6d"][idx]
                    row["raw_pelvis_gram"] = rot6d_gram_error(raw, 1)["pelvis"]
                label = f"{mode}/{task}/{key}"
                report[label] = row
                for j, h in enumerate(a):
                    cards.setdefault(str(h), {})[label] = {
                        "donor": int(k[j]),
                        "active": z["active"][idx[j]].tolist(),
                        "gap_cm": float(gap[j] * 100),
                        "depth_mm": float(depth[j] * 1000),
                        "clear": bool(clear[j]),
                        "passed": bool(passed[j]),
                    }
    if not np.array_equal(*pairs):
        raise ValueError("Free and stance comparisons require identical pairs")
    return report, cards
