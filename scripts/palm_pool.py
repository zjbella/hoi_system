"""Compile generated 13-knot G1 motions for a trained 27-D palm executor.

This is a separate policy binding. Recollect physics before fitting its selector.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from genrl.contact.geometry import Kinematics

from hoi_geometry.palm import BASE_NAMES, descriptor


def compile_target(p, names):
    links = {k: names[k] for k in names}
    links["contact_body_names"] = np.r_[
        links["contact_body_names"], np.array(BASE_NAMES)
    ]
    fk = Kinematics(links, "cpu")
    pose = torch.as_tensor(p["clip"][:, 9], dtype=torch.float32)
    result = []
    for batch in pose.split(512):
        result.append(fk(batch))
    joints = torch.cat(result)
    fingers = joints[:, :12].reshape(-1, 2, 6, 3)
    base = joints[:, 12:].reshape(-1, 2, 3, 3)
    target = descriptor(base, fingers, torch.as_tensor(p["center"]))
    assert torch.isfinite(target).all()
    np.testing.assert_allclose(
        p["detail"].reshape(-1, 2, 3, 33)[:, :, -1, 6:24],
        fingers.flatten(2).numpy(),
        atol=1e-4,
    )
    return target.numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    ap.add_argument("--policy", type=Path, required=True)
    a = ap.parse_args()
    p = dict(np.load(a.source))
    # Keep only physical requests and resets. Old policy scores are inapplicable.
    from generate import TRANSFER

    keys = (
        *TRANSFER,
        "host",
        "family",
        "clock",
        "case",
        "lane",
        "mode_id",
        "mass_ratio",
        "split",
        "goal_id",
        "goal",
        "quat",
        "task",
        "frame",
    )
    out = {k: v for k, v in p.items() if k in keys or k.startswith("reset_")}
    out.update(
        palm_targets=compile_target(p, np.load("configs/links.npz")),
        policy=np.asarray(str(a.policy.resolve(strict=True))),
    )
    a.destination.mkdir(parents=True, exist_ok=False)
    np.savez(a.destination / "pool.npz", **out)
