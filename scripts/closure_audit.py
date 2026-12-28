"""Replay reward terms from captured alignment and table contact, without changing actions."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/hoi1"))
from opposition import ContactPulse, loaded_surface


def measure(d):
    z = np.load(d / "native.trace.npz")
    a = np.load(d / "alignment_runtime.npz")
    raw = np.load("../weave24/newrl/data/weave/smalltable_rollout.npz")
    mesh = trimesh.load("data/objects/smalltable/smalltable.obj", force="mesh")
    boxes = torch.tensor(
        np.stack([x.bounds for x in mesh.split(only_watertight=False)]),
        dtype=torch.float32,
    )
    time = a["reward"]
    live = np.arange(len(time))[:, None] < z["length"]
    clip = np.where(live, time[:, :, 1], 0)
    idx = (raw["motion_lengths"].cumsum() - raw["motion_lengths"])[clip] + np.where(
        live, time[:, :, 0], 0
    )
    lbl = raw["contact_label"][idx[..., None], a["body_order"]] > 0
    np.testing.assert_array_equal(lbl[live], time[:, :, 2:][live])
    pos = (
        raw["body_pos_w"][idx[..., None], a["body_order"]]
        - raw["object_pos_w"][idx][..., None, :]
    )
    mat = (
        Rotation.from_quat(raw["object_quat_w"][idx].reshape(-1, 4)[:, [1, 2, 3, 0]])
        .as_matrix()
        .reshape(*idx.shape, 3, 3)
    )
    n = live.shape[1]
    fingers = torch.tensor(pos @ mat, dtype=torch.float32).reshape(
        len(live), n, 2, 6, 3
    )
    labels = torch.from_numpy(lbl & live[..., None]).reshape(len(live), n, 2, 6)
    force = torch.from_numpy(z["force"].astype("f")).reshape(len(live), n, 2, 6)
    patch = torch.from_numpy(z["patch"].astype("f")).reshape(len(live), n, 2, 6, 3)
    pulse = ContactPulse(n, "cpu", 10, 5)
    old = []
    new = []
    weight = []
    for tick in range(len(live)):
        args = (fingers[tick], labels[tick], force[tick], patch[tick], boxes)
        v, valid, want, previous = loaded_surface(*args, audit=True)
        u, _, _, gate = loaded_surface(
            *args, audit=True, pulse=pulse, frame=torch.full((n,), tick + 1)
        )
        assert (u <= v + 1e-6).all()
        assert not (
            gate
            & ~(valid[:, :, :2].any(-1) & valid[:, :, 2:].any(-1) & want & previous)
        ).any()
        old.append(previous)
        new.append(gate)
        weight.append((v.sum().item(), u.sum().item()))
    old, new = map(torch.stack, [old, new])
    summary = dict(
        episodes=n,
        old_paid_hand_frames=int(old.sum()),
        pulse_paid_hand_frames=int(new.sum()),
        old_episodes=int(old.any(0).any(1).sum()),
        pulse_episodes=int(new.any(0).any(1).sum()),
        total_opposition_weight=np.sum(weight, axis=0).tolist(),
    )
    print(d, summary)
    (d / "pulse.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    measure(ap.parse_args().folder)
