"""Evaluate pre/post-trained generators with the same latent interpolations.

The score is the simulator-measured pre-contact object xyz drift. Dataset
motions are used to construct the flow latent interpolation and its pinned
first frame; their object height is never used as a reward target.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import numpy as np

from generator_eval_common import (
    DEFAULT_WEAVE_ROOT, load_generator, load_windows, reference_shim,
    object_shape_table, sample_windows, shown,
)
from genrl.rl.condition_sampler import InitialStateSampler
from genrl.rl.object_hoi_env import ObjectHoiRollout
from genrl.rl.sim_rewards import ObjectPositionDriftReward
from genrl.rl.utils import set_seed
from genrl.data.segments import OBJECT_POS, OBJECT_VEL, position_velocity_consistency


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--posttrained", default=None)
    parser.add_argument("--weave-root", default=str(DEFAULT_WEAVE_ROOT))
    parser.add_argument("--object", default="smalltable")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--invert-iters", type=int, default=12)
    parser.add_argument("--cond-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--z-scale", type=float, default=0.01)
    parser.add_argument("--still-scale", type=float, default=0.25)
    parser.add_argument("--alpha-min", type=float, default=0.0)
    parser.add_argument("--alpha-max", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default=None)
    parser.add_argument("--log-dir", default="logs/eval_penetration_posttrain")
    return parser.parse_args()


def scalar_info(info: dict[str, object]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in info.items()
        if key != "_frame_rewards" and isinstance(value, (int, float))
    }


@torch.no_grad()
def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    pretrained, _cfg, saved = load_generator(args.pretrained, device)
    mean = torch.as_tensor(saved["mean"], dtype=torch.float32, device=device)
    std = torch.as_tensor(saved["std"], dtype=torch.float32, device=device)
    data_root = reference_shim(
        args.weave_root, args.split, [args.object],
        workdir=Path(args.log_dir) / "reference_shim",
    )
    raw, _hz, anchors, names, _motions = load_windows(
        root=data_root, split=args.split, objects=[args.object],
    )
    geom = object_shape_table(Path(args.weave_root), np.asarray(names)).float()
    raw = (raw.to(device) - mean) / std

    def invert_fn(motion, prefix, geom_batch):
        return pretrained.invert(
            motion,
            prefix=prefix,
            geom=geom_batch,
            steps=args.steps,
            iters=args.invert_iters,
        )

    sampler = InitialStateSampler(
        raw=raw,
        geom=geom,
        cond_steps=args.cond_steps,
        invert_fn=invert_fn,
        alpha_min=args.alpha_min,
        alpha_max=args.alpha_max,
        device=device,
    )
    initial = sampler.sample(args.count)

    models = {"pretrained": pretrained}
    if args.posttrained:
        posttrained, _post_cfg, _post_saved = load_generator(args.posttrained, device)
        models["posttrained"] = posttrained

    generated = {}
    for name, model in models.items():
        normalized = sample_windows(
            model,
            initial["prefix"],
            initial["geom"],
            length=raw.shape[1],
            steps=args.steps,
            seed=args.seed,
            source=initial["source"],
        )
        generated[name] = normalized * std + mean

    env = ObjectHoiRollout(
        object_hoi_root="/ssd/cv/hoi/object_hoi",
        active_adaptation_root="/ssd/cv/hoi/active-adaptation",
        backend="mjlab",
        device=device,
        target_z=0.0,
        num_envs=args.count,
        target_mode="penetration",
        z_scale=args.z_scale,
        cond_steps=args.cond_steps,
        motion_hz=10,
        trajectory_reward=ObjectPositionDriftReward(args.still_scale),
    )

    report: dict[str, object] = {
        "split": args.split,
        "seed": args.seed,
        "count": args.count,
        "left_ids": initial["left_ids"].tolist(),
        "right_ids": initial["right_ids"].tolist(),
        "alpha": initial["alpha"].cpu().tolist(),
    }
    for name, clips in generated.items():
        anchor = torch.lerp(anchors[initial["left_ids"]].to(device),
                            anchors[initial["right_ids"]].to(device), initial["alpha"][:, None])
        rewards, info = env(shown(clips, anchor))
        consistency = position_velocity_consistency(clips, fps=10)
        report[name] = {
            "reward_mean": rewards.mean().item(),
            "reward_std": rewards.std(unbiased=False).item(),
            "object_velocity_mean_mps": clips[..., OBJECT_VEL].norm(dim=-1).mean().item(),
            **{f"consistency/{key}": value for key, value in consistency.items()},
            **scalar_info(info),
        }

    if "posttrained" in generated:
        delta = generated["posttrained"] - generated["pretrained"]
        report["change"] = {
            "object_z_abs_mean_m": delta[..., OBJECT_POS.start + 2].abs().mean().item(),
            "object_xyz_abs_mean_m": delta[..., OBJECT_POS].norm(dim=-1).mean().item(),
            "all_features_rms": delta.square().mean().sqrt().item(),
        }

    text = json.dumps(report, indent=2, sort_keys=True)
    print(text, flush=True)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")


if __name__ == "__main__":
    main()
