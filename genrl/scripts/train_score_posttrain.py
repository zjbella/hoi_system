"""Fine-tune a full-feature flow residual against a frozen differentiable score."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from generator_eval_common import load_generator, load_windows, object_shape_table, reference_shim
from genrl.rl.direct_stationarity import sample_with_grad
from genrl.rl.motion_prior import MotionPrior
from genrl.rl.residual_policy import ResidualPolicy
from genrl.rl.utils import freeze, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--score", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--weave-root", default="remote_weave")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-count", type=int, default=32)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--anchor-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    set_seed(args.seed)
    device = torch.device("cuda")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(out / "tensorboard"))
    flow, _, saved = load_generator(args.checkpoint, device)
    freeze(flow)
    mean = torch.as_tensor(saved["mean"], device=device)
    std = torch.as_tensor(saved["std"], device=device)
    root = reference_shim(args.weave_root, "train", ["smalltable"], workdir=out / "reference_shim")
    raw, _, _, names, _ = load_windows(root, "train", ["smalltable"])
    raw = (raw.to(device) - mean) / std
    geom = object_shape_table(Path(args.weave_root), np.asarray(names)).to(device)
    score = MotionPrior.load(args.score, device)
    policy = ResidualPolicy(raw.shape[-1], geom.shape[-1], residual_scale=1.0).to(device)
    optim = torch.optim.AdamW(policy.parameters(), lr=args.lr)
    rng = torch.Generator(device=device).manual_seed(args.seed + 12345)
    ids = torch.randperm(len(raw), generator=rng, device=device)[:args.eval_count]
    fixed_prefix = raw[ids, :1]
    fixed_geom = geom[ids]
    fixed_source = torch.randn(raw[ids].shape, generator=rng, device=device)

    @torch.no_grad()
    def evaluate(step):
        rewards, shifts = [], []
        for start in range(0, len(ids), args.batch_size):
            end = start + args.batch_size
            source, prefix, geometry = fixed_source[start:end], fixed_prefix[start:end], fixed_geom[start:end]
            result, _ = sample_with_grad(flow, policy, source, prefix, geometry, args.steps)
            base = flow.sample(source.shape, steps=args.steps, prefix=prefix, geom=geometry, source=source)
            rewards.append(score(result * std + mean).mean(1))
            shifts.append(((result - base) * std).square().mean((1, 2)).sqrt())
        reward = torch.cat(rewards).mean().item()
        shift = torch.cat(shifts).mean().item()
        writer.add_scalar("fixed_eval/score", reward, step)
        writer.add_scalar("fixed_eval/physical_feature_rms_change", shift, step)
        print(f"[fixed {step:04}] score={reward:.6f} physical_rms_change={shift:.6f}", flush=True)
        return reward

    evaluate(0)
    for step in range(1, args.iterations + 1):
        ids_batch = torch.randint(len(raw), (args.batch_size,), device=device)
        prefix, geometry = raw[ids_batch, :1], geom[ids_batch]
        source = torch.randn_like(raw[ids_batch])
        generated, anchor = sample_with_grad(flow, policy, source, prefix, geometry, args.steps)
        reward = score(generated * std + mean).mean()
        loss = -reward + args.anchor_weight * anchor
        optim.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optim.step()
        writer.add_scalar("train/score", reward.item(), step)
        writer.add_scalar("train/anchor", anchor.item(), step)
        writer.add_scalar("train/grad_norm", grad.item(), step)
        if step % 20 == 0 or step == args.iterations:
            evaluate(step)
            torch.save({"flow_state_dict": flow.state_dict(), "noise_policy_state_dict": policy.state_dict(),
                        "mean": mean.cpu(), "std": std.cpu(), "iteration": step,
                        "args": {**vars(args), "residual_scale": 1.0}},
                       out / f"flow_score_{step:06d}.pt")
    writer.close()


if __name__ == "__main__":
    main()
