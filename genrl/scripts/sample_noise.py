"""Pin one precontact state and draw K samples from the original geometry-conditioned EMA."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from genrl.data.geometry import object_shape_table
from genrl.data.segments import (
    clips_to_features,
    compose_rotation_anchor,
    make_rotations_relative,
    project_rot6d,
)
from genrl.data.weave import JOINT_NAMES
from genrl.train_common import build_model
from omegaconf import OmegaConf

root = Path(__file__).resolve().parents[1]


def prefix_from_rollout(bc, host):
    # The bank defines ONLY the starting instant. Do not use remaining reference frames.
    with np.load(bc / "outputs/bank.npz") as bank:
        assert str(bank["mode"]) == "rollout_exact"
        assert 0 <= host < len(bank["event"])
        start = int(bank["reference_window_start"][host])
        name = bank["motion_names"][host]
    assert (
        list(JOINT_NAMES)
        == yaml.safe_load((bc / "data/meta.yaml").read_text())["joint_names"]
    )
    with np.load(bc / "data/smalltable_rollout.npz") as z:
        assert name == z["motion_names"][host]
        row = int(z["motion_lengths"][:host].sum()) + start
        data = {
            k: z[k][row : row + 1]
            for k in (
                "joint_pos",
                "joint_vel",
                "body_pos_w",
                "body_quat_w",
                "body_lin_vel_w",
                "object_pos_w",
                "object_quat_w",
                "object_lin_vel_w",
            )
        }
    x = SimpleNamespace(
        **data,
        num_clips=1,
        motion_lengths=np.array([1]),
        clip_slice=lambda _: slice(0, 1),
    )
    return torch.from_numpy(clips_to_features(x))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", type=int, default=0)
    ap.add_argument(
        "--prefix",
        type=Path,
        help="Optional unnormalized, pelvis-centered (130,) .npy replacing the example",
    )
    ap.add_argument("--object", default="smalltable")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--device", default="cpu")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--seed", type=int, default=42)
    group.add_argument(
        "--source", type=Path, help="Explicit noise .npy or a previous output .npz"
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists() or args.out.suffix != ".npz":
        ap.error("choose a new output .npz")
    if args.k < 1 or args.steps < 2:
        ap.error("k must be positive and steps >=2")
    if not args.prefix and args.object != "smalltable":
        ap.error("pass a compatible --prefix for a new object")
    bc = root.parent / "hoi_rollout_bc"
    prefix = (
        prefix_from_rollout(bc, args.host)
        if args.prefix is None
        else torch.tensor(np.load(args.prefix), dtype=torch.float32).reshape(1, 1, 130)
    )
    (ck,) = root.glob("outputs/flow_matching-unet-geom/*/checkpoints/last.pt")
    state = torch.load(ck, map_location="cpu", mmap=True, weights_only=False)
    cfg = OmegaConf.create(state["config"])
    assert cfg.cond_steps == 1 and cfg.data.relative_rotation
    flow = build_model(cfg)
    flow.load_state_dict(state["ema"], strict=True)
    flow.to(args.device).eval()
    geom = object_shape_table(bc / "data", np.array([args.object])).to(args.device)
    mu = state["mean"].reshape(1, 1, 130)
    sd = state["std"].reshape(1, 1, 130)
    rel, anchor = make_rotations_relative(prefix)
    known = ((rel - mu) / sd).expand(args.k, -1, -1)
    shape = (args.k, 10, 130)
    if args.source:
        noise = np.load(args.source)
        if args.source.suffix == ".npz":
            noise = noise["source"]
        z = torch.as_tensor(noise, dtype=torch.float32)
    else:
        z = torch.randn(shape, generator=torch.Generator().manual_seed(args.seed))
    if (
        tuple(z.shape) != shape
        or not torch.isfinite(z).all()
        or not torch.isfinite(known).all()
    ):
        ap.error("invalid noise or prefix")
    y = flow.sample(
        shape,
        steps=args.steps,
        prefix=known.to(args.device),
        geom=geom.expand(args.k, -1),
        source=z,
    )
    absolute = compose_rotation_anchor(
        project_rot6d(y.cpu() * sd + mu), anchor.expand(args.k, -1)
    )
    torch.testing.assert_close(
        absolute[:, :1], prefix.expand(args.k, -1, -1), atol=2e-5, rtol=0
    )
    assert torch.isfinite(absolute).all()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        source=z.numpy(),
        clip=absolute.numpy(),
        prefix=prefix.numpy(),
        object_name=args.object,
        steps=args.steps,
    )
    print(
        args.out,
        absolute.shape,
        "mean pairwise final joint distance",
        torch.pdist(absolute[:, -1, :53]).mean().item() if args.k > 1 else None,
    )


if __name__ == "__main__":
    main()
