"""Train a masked residual flow, or sample an event-aligned bank from its weights."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import trimesh
from omegaconf import OmegaConf
from scipy.spatial import cKDTree

from genrl.contact.flow import Adapter, fit, generate, stance_channels, surface_gap
from genrl.contact.geometry import Kinematics, correct_pose
from genrl.data.geometry import object_shape_table
from genrl.data.segments import (
    make_rotations_relative,
    position_velocity_consistency,
    rot6d_gram_error,
)
from genrl.train_common import build_model


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def event_targets(z, motion, surface):
    frames = z["reference_window_start"] + (z["generated_features"].shape[1] - 1) * int(
        z["reference_frame_stride"]
    )
    assert np.array_equal(z["reference_indices"], np.arange(len(frames)))
    with np.load(motion, allow_pickle=False) as src:
        offsets = np.cumsum(src["motion_lengths"]) - src["motion_lengths"]
        ids = [list(z["body_names"]).index(n) for n in z["contact_body_names"]]
        label = (src["contact_label"][offsets + frames][:, ids] > 0).reshape(-1, 2, 6)
    p = z["contact_pos_obj"].reshape(-1, 2, 6, 3)
    center = (p * label[..., None]).sum(2) / label.sum(-1, keepdims=True).clip(min=1)
    active = label.any(2)
    assert active.any(1).all()
    return (
        frames,
        surface[cKDTree(surface).query(center)[1]] * active[..., None],
        active,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train", "sample"])
    for key in ("hoi", "checkpoint", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    for key, val in {
        "seed": 42,
        "updates": 600,
        "steps": 12,
        "refine": 25,
        "batch": 32,
        "rank": 0,
        "world": 1,
    }.items():
        p.add_argument("--" + key, type=int, default=val)
    p.add_argument(
        "--free",
        action="store_true",
        help="Condition on the first frame only, with fixed object and a hand request.",
    )
    args = p.parse_args()
    if not 0 <= args.rank < args.world or args.batch % 2:
        p.error("Bad shard or uneven pair batch")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    bank = args.hoi / "outputs/generated_motion_novel_reconstruct.npz"
    motion = args.hoi / "data/smalltable_42clip_var5.npz"
    obj = args.hoi / "data/objects/smalltable"
    z = dict(np.load(bank))
    assert str(z["mode"]) == "reconstruct" and digest(motion) == str(z["motion_sha256"])
    assert digest(args.checkpoint) == str(z["checkpoint_sha256"])
    event, points, enabled = event_targets(z, motion, np.load(obj / "surface.npy"))
    device = "cuda"
    torch.manual_seed(args.seed)

    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)

    saved = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False, mmap=True
    )
    model = build_model(OmegaConf.create(saved["config"]))
    model.load_state_dict(saved["ema"])
    flow = model.to(device).eval().requires_grad_(False)
    mean, std = saved["mean"].to(device), saved["std"].to(device)
    geom = (
        object_shape_table(args.hoi / "data", np.array(["smalltable"]))[0]
        .to(device)
        .reshape(1, -1)
    )
    raw = tensor(z["generated_features"])
    rel, anchor = make_rotations_relative(raw)
    x = (rel - mean) / std
    fk = Kinematics(z, device)
    assert (fk(raw[:, -1]) - tensor(z["contact_pos_obj"])).norm(dim=-1).max() < 0.001
    stance = stance_channels(fk.names, device)
    center = tensor(points)
    active = tensor(enabled).bool()
    fam = np.array([name.rsplit("_v", 1)[0] for name in z["motion_names"]])
    held = np.isin(fam, np.unique(fam)[::5])
    tr = torch.tensor(np.where(~held)[0], device=device)
    metadata = {
        "bank_sha": digest(bank),
        "checkpoint_sha": str(z["checkpoint_sha256"]),
        "seed": args.seed,
    }
    if args.action == "train":
        adapter = fit(flow, geom, x, center, active, tr, stance, args.updates)
        torch.save(
            dict(
                adapter=adapter.state_dict(),
                train=tr.cpu(),
                test=torch.tensor(np.where(held)[0]),
                **metadata,
            ),
            out / "adapter.pt",
        )
        (out / "training.json").write_text(
            json.dumps(vars(args), default=str, indent=2)
        )
        return
    weights = torch.load(out / "adapter.pt", map_location=device, weights_only=True)
    assert all(weights[k] == v for k, v in metadata.items())
    adapter = Adapter().to(device)
    adapter.load_state_dict(weights["adapter"])
    adapter.requires_grad_(False).eval()
    parts = trimesh.load(obj / "smalltable.obj", force="mesh").split(
        only_watertight=False
    )
    bounds = tensor(np.stack([part.bounds for part in parts]))
    donors = np.load(args.hoi / "outputs/audit_donors.npy")
    assert len(donors) == len(fam) and np.all(fam[donors] != fam)
    rows = np.arange(len(fam))
    sample = rows[held] if args.free else rows
    host = np.repeat(sample, 2)
    request = np.stack([sample, donors[sample]], 1).flatten()
    dest = out / ("free" if args.free else "stance")
    dest.mkdir(exist_ok=True)
    (dest / f"settings_{args.rank}.json").write_text(
        json.dumps(vars(args), default=str, indent=2)
    )
    noise = torch.randn(
        raw.shape,
        device=device,
        generator=torch.Generator(device=device).manual_seed(args.seed + 1),
    )
    for start in range(args.rank * args.batch, len(host), args.batch * args.world):
        h = host[start : start + args.batch]
        k = request[start : start + args.batch]
        prefix, masked, optimized, unprojected = generate(
            flow,
            adapter,
            geom,
            x,
            center,
            active,
            stance,
            mean,
            std,
            anchor,
            fk,
            bounds,
            h,
            k,
            noise[h],
            pin_stance=not args.free,
            steps=args.steps,
            refine=args.refine,
        )
        final = correct_pose(optimized, center[k], active[k], fk, bounds)
        if not args.free:
            assert (final[..., 53:62] - raw[h, ..., 53:62]).abs().max() < 1e-4
        assert (final[:, 0] - raw[h, 0]).abs().max() < 1e-4
        assert (final[:, :, 62:71] - raw[h, :1, 62:71]).abs().max() < 1e-4
        finger, arm, palm = fk(final, True)
        path = finger.reshape(len(h), 10, 2, 6, 3)
        gap = (path[:, -1] - center[k, :, None]).norm(dim=-1).amin(-1)
        mid = bounds.mean(1)
        half = (bounds[:, 1] - bounds[:, 0]) / 2
        depth = (-surface_gap(torch.cat((arm, palm), dim=-2), mid, half)).relu().amax(1)
        idle_gap = surface_gap(path[:, -1], mid, half)
        ok = (
            ((gap <= 0.08) | ~active[k]).all(1)
            & (depth <= 0.003)
            & ((idle_gap >= 0.015) | active[k]).all(1)
        )
        clips = {"frozen": prefix, "masked": masked, "dflow": optimized, "final": final}
        payload = {
            "host": h,
            "donor": k,
            "held": held[h],
            "event": event[h],
            "center": points[k],
            "active": enabled[k],
            "motion_sha": z["motion_sha256"],
            "bank_sha": metadata["bank_sha"],
        }
        for key, val in dict(
            **clips,
            valid=ok,
            depth=depth,
            gap=gap,
            path=path.mean(-2),
            raw6d=unprojected[..., 56:62],
        ).items():
            if not torch.isfinite(val).all():
                raise ValueError(key)
            payload[key] = val.cpu().numpy()
        np.savez_compressed(dest / f"batch_{start:04d}.npz", **payload)
        print(
            start,
            len(h),
            int(ok.sum()),
            rot6d_gram_error(unprojected, 1),
            position_velocity_consistency(final, 10),
            flush=True,
        )


if __name__ == "__main__":
    main()
