"""Train a residual flow policy for object stillness and ground clearance."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from generator_eval_common import (
    load_generator, load_windows, object_shape_table, reference_shim, shown,
)
from genrl.data.segments import OBJECT_POS
from genrl.rl.condition_sampler import InitialStateSampler
from genrl.rl.direct_stationarity import (
    contact_penetration_loss, object_stillness_loss, sample_with_grad, support_height,
)
from genrl.rl.residual_policy import ResidualPolicy
from genrl.rl.object_hoi_env import ObjectHoiRollout
from genrl.rl.sim_rewards import ObjectPositionDriftReward
from genrl.rl.utils import freeze, set_seed


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--init-policy-checkpoint")
    parser.add_argument("--weave-root", default="/ssd/cv/hoi/genrl/remote_weave")
    parser.add_argument("--object", default="smalltable")
    parser.add_argument("--object-hoi-root", default="/ssd/cv/hoi/object_hoi")
    parser.add_argument("--active-adaptation-root", default="/ssd/cv/hoi/active-adaptation")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--invert-iters", type=int, default=12)
    parser.add_argument("--cond-steps", type=int, default=1)
    parser.add_argument("--alpha-min", type=float, default=0.5)
    parser.add_argument("--alpha-max", type=float, default=0.5)
    parser.add_argument("--real-source-fraction", type=float, default=0.5)
    parser.add_argument("--failure-sampling-fraction", type=float, default=0.5)
    parser.add_argument("--failure-ema", type=float, default=0.95)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--fixed-eval-count", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--actor-lr", type=float, default=3e-4)
    parser.add_argument("--endpoint-feedback", action="store_true")
    parser.add_argument("--all-features", action="store_true",
                        help="Allow residual velocity on every motion feature")
    parser.add_argument("--gain-lr", type=float, default=.03)
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--anchor-coef", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--still-scale", type=float, default=0.25)
    parser.add_argument("--penetration-scale", type=float, default=0.05)
    parser.add_argument("--penetration-weight", type=float, default=2.0)
    parser.add_argument("--contact-tail", type=float, default=1.)
    parser.add_argument("--clearance-target-m", type=float, default=None)
    parser.add_argument("--contact-rotation-gradient", action="store_true")
    parser.add_argument("--fit-real-indices", type=int, nargs="+",
                        help="Diagnostic only: train on these fixed real noise/prefix pairs.")
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixed-real-seed", type=int, default=123)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--log-dir", default="logs/flow_direct_still_ground")
    parser.add_argument("--save-dir", default="outputs/flow_direct_still_ground")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.steps < 1 or args.eval_interval < 1 or args.batch_size < 1:
        raise ValueError("steps, eval_interval and batch_size must be positive")
    if args.fixed_eval_count % args.batch_size:
        raise ValueError("fixed-eval-count must be divisible by batch-size")
    set_seed(args.seed)
    device = torch.device(args.device)
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(args.log_dir)

    flow, _config, saved = load_generator(args.checkpoint, device)
    freeze(flow)
    mean = torch.as_tensor(saved["mean"], dtype=torch.float32, device=device)
    std = torch.as_tensor(saved["std"], dtype=torch.float32, device=device)
    reference = reference_shim(
        args.weave_root, "train", [args.object],
        workdir=Path(args.log_dir) / "reference_shim",
    )
    raw, _hz, anchors, names, _motions = load_windows(
        reference, "train", [args.object]
    )
    geom = object_shape_table(Path(args.weave_root), np.asarray(names)).float()
    raw = (raw.to(device) - mean) / std

    def invert_fn(motion, prefix, geometry):
        return flow.invert(motion, prefix=prefix, geom=geometry,
                           steps=args.steps, iters=args.invert_iters)

    sampler = InitialStateSampler(
        raw=raw, geom=geom, cond_steps=args.cond_steps,
        invert_fn=invert_fn, alpha_min=args.alpha_min,
        alpha_max=args.alpha_max,
        failure_sampling_fraction=args.failure_sampling_fraction,
        failure_ema=args.failure_ema, device=device,
    )

    def real_sources(count, ids=None):
        if ids is None:
            ids = torch.randint(raw.shape[0], (count,))
        prefix = raw[ids, :args.cond_steps]
        source = torch.randn_like(raw[ids])
        source[:, :args.cond_steps] = prefix
        return {
            "source": source, "prefix": prefix, "geom": geom[ids].to(device),
            "left_ids": ids, "right_ids": ids, "alpha": torch.zeros(count, device=device),
        }

    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type == "cuda" else []):
        real_count = min(6, args.fixed_eval_count)
        real_ids = torch.from_numpy(
            np.linspace(0, raw.shape[0] - 1, real_count).round().astype(np.int64)
        )
        torch.manual_seed(args.fixed_real_seed)
        real_fixed = real_sources(real_count, real_ids)
        if real_count < args.fixed_eval_count:
            torch.manual_seed(args.seed + 10000)
            interpolated_fixed = sampler.sample(args.fixed_eval_count - real_count)
            fixed = {
                key: torch.cat((real_fixed[key], interpolated_fixed[key]))
                for key in ("source", "prefix", "geom", "left_ids", "right_ids", "alpha")
            }
        else:
            fixed = real_fixed

    initial_state = {}
    if args.init_policy_checkpoint:
        initial_state = torch.load(
            args.init_policy_checkpoint, map_location="cpu", weights_only=False
        )["noise_policy_state_dict"]
        args.endpoint_feedback |= "endpoint_gain" in initial_state
    policy = ResidualPolicy(
        feature_dim=raw.shape[-1], geom_dim=geom.shape[-1],
        hidden_dim=256, residual_scale=args.residual_scale,
        feature_indices=None if args.all_features else list(range(OBJECT_POS.start, OBJECT_POS.stop)),
        endpoint_feedback=args.endpoint_feedback,
    ).to(device)
    if initial_state:
        if args.endpoint_feedback and "endpoint_gain" not in initial_state:
            initial_state["endpoint_gain"] = policy.endpoint_gain.detach().clone()
        policy.load_state_dict({
            key: value for key, value in initial_state.items()
            if not key.startswith("sigma_head.")
        })
    groups = [{"params": [p for p in policy.parameters() if p is not policy.endpoint_gain]}]
    if policy.endpoint_gain is not None:
        groups.append({"params": [policy.endpoint_gain], "lr": args.gain_lr})
    optimizer = torch.optim.AdamW(groups, lr=args.actor_lr)
    reward_fn = ObjectHoiRollout(
        object_hoi_root=args.object_hoi_root,
        active_adaptation_root=args.active_adaptation_root,
        backend="mjlab", device=device, target_z=0.0,
        num_envs=args.batch_size, target_mode="penetration", z_scale=0.01,
        cond_steps=args.cond_steps, motion_hz=10,
        trajectory_reward=ObjectPositionDriftReward(args.still_scale),
    )

    if not 0 < args.contact_tail <= 1:
        raise ValueError("contact-tail must be in (0,1]")
    vertices = None
    if args.contact_rotation_gradient or args.clearance_target_m is not None:
        mesh = Path(args.weave_root) / "objects" / args.object / f"{args.object}.obj"
        vertices = torch.tensor([list(map(float, line.split()[1:4]))
                                 for line in mesh.read_text().splitlines() if line.startswith("v ")],
                                device=device)
    if args.fit_real_indices and (len(args.fit_real_indices) != args.batch_size
                                 or not all(0 <= i < real_count for i in args.fit_real_indices)):
        raise ValueError("Provide one fixed real index per batch item")

    def trajectory_cost(result, batch, index=slice(None), report_start=None, eval_step=None):
        left = anchors[batch["left_ids"][index]].to(device)
        right = anchors[batch["right_ids"][index]].to(device)
        blend = torch.lerp(left, right, batch["alpha"][index, None])
        physical = result * std + mean
        replay_reward, info = reward_fn(shown(physical.detach(), blend))
        depth = info["_ground_penetration"]
        still = object_stillness_loss(result, std, args.still_scale)
        support = (support_height(physical, blend, vertices, depth.shape[1] + 1)
                   if vertices is not None else None)
        if args.clearance_target_m is not None:
            z = physical[..., OBJECT_POS.stop - 1]
            z = torch.nn.functional.interpolate(z[:, None], size=depth.shape[1]+1,
                                                mode="linear", align_corners=True)[:, 0, 1:]
            height = z + support
            error = (height - args.clearance_target_m).abs()
            if report_start is not None:
                for i, trace in enumerate(height):
                    for name, value in (("min_m", trace.min()), ("mean_m", trace.mean()),
                                        ("max_m", trace.max()), ("mae_m", error[i].mean())):
                        writer.add_scalar(f"fixed_eval/case_{report_start+i:02d}/clearance_{name}",
                                          value.item(), eval_step)
                    print(f"[clearance {report_start+i:02d}] min={trace.min().item():.5f} "
                          f"mean={trace.mean().item():.5f} max={trace.max().item():.5f} "
                          f"mae={error[i].mean().item():.5f}")
            # Emphasize the worst clearance while retaining supervision on every frame.
            clearance = (error.mean(1) + error.amax(1)) * 0.5 / args.penetration_scale
            return still + args.penetration_weight * clearance, still, depth, replay_reward
        penetration = contact_penetration_loss(result, std, depth, args.penetration_scale,
                                              tail_fraction=args.contact_tail, support=support)
        costs = still + args.penetration_weight * penetration
        return costs, still, depth, replay_reward

    @torch.no_grad()
    def evaluate(step):
        objective, stillness, depths = [], [], []
        for start in range(0, args.fixed_eval_count, args.batch_size):
            end = start + args.batch_size
            result, _ = sample_with_grad(
                flow, policy, fixed["source"][start:end],
                fixed["prefix"][start:end], fixed["geom"][start:end], args.steps,
            )
            cost, _, depth, simulator_reward = trajectory_cost(result, fixed, slice(start, end), start, step)
            objective.append(cost)
            stillness.append(simulator_reward)
            depths.append(depth)
        for idx, trace in enumerate(torch.cat(depths)[:real_count]):
            writer.add_scalar(f"fixed_eval/case_{idx:02d}/sensor_peak_m", trace.max().item(), step)
            writer.add_scalar(f"fixed_eval/case_{idx:02d}/sensor_mean_m", trace.mean().item(), step)
            print(f"[case {idx:02d} {step:06d}] peak={trace.max().item():.6f} "
                  f"mean={trace.mean().item():.6f} active={(trace>0).float().mean().item():.3f}")
        score = -torch.cat(objective).mean().item()
        depth_mean = torch.cat(depths).mean().item()
        for label, region in (("real", slice(0, real_count)), ("interp", slice(real_count, None))):
            drift = -torch.cat(stillness)[region] * args.still_scale
            if drift.numel():
                pen = torch.cat(depths)[region].mean().item()
                writer.add_scalar(f"fixed_eval/{label}_drift_m", drift.mean().item(), step)
                writer.add_scalar(f"fixed_eval/{label}_penetration_m", pen, step)
                print(f"[{label} {step:06d}] drift_m={drift.mean().item():.5f} depth_m={pen:.5f}")
        writer.add_scalar("fixed_eval/reward_mean", score, step)
        writer.add_scalar("fixed_eval/stillness_reward_mean",
                          torch.cat(stillness).mean().item(), step)
        writer.add_scalar("fixed_eval/ground_penetration_mean_m", depth_mean, step)
        print(f"[fixed eval {step:06d}] objective={score:.5f} "
              f"penetration={depth_mean:.5f}m", flush=True)
        return score

    best_score = evaluate(0)
    for iteration in range(args.iterations):
        initial = (
            {k: v[args.fit_real_indices] for k, v in fixed.items()} if args.fit_real_indices else
            real_sources(args.batch_size)
            if torch.rand(()) < args.real_source_fraction
            else sampler.sample(args.batch_size)
        )
        generated, anchor = sample_with_grad(
            flow, policy, initial["source"], initial["prefix"], initial["geom"], args.steps)
        costs, still, depth, _ = trajectory_cost(generated, initial)
        loss = costs.mean() + args.anchor_coef * anchor
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), args.max_grad_norm
        )
        optimizer.step()
        sampler.update_difficulty(
            initial["left_ids"], initial["right_ids"], costs.detach()
        )
        writer.add_scalar("train/reward", -costs.mean().item(), iteration)
        writer.add_scalar("train/actor_loss", loss.item(), iteration)
        writer.add_scalar("train/task_cost", costs.mean().item(), iteration)
        writer.add_scalar("train/clearance_or_penetration_cost",
                          ((costs - still) / args.penetration_weight).mean().item(), iteration)
        writer.add_scalar("train/policy_residual_rms", anchor.sqrt().item(), iteration)
        writer.add_scalar("train/stillness", still.mean().item(), iteration)
        writer.add_scalar("train/ground_penetration_mean_m",
                          depth.mean().item(), iteration)
        writer.add_scalar("train/anchor", anchor.item(), iteration)
        writer.add_scalar("train/grad_norm_preclip", grad_norm.item(), iteration)
        if iteration % 10 == 0:
            print(
                f"[{iteration:05d}] objective={-costs.mean().item():.5f} "
                f"penetration={depth.mean().item():.5f}m "
                f"anchor={anchor.item():.5f} grad={grad_norm.item():.4f}",
                flush=True,
            )
        step = iteration + 1
        if step % args.eval_interval == 0 or step == args.iterations:
            score = evaluate(step)
            checkpoint = {
                "iteration": step,
                "flow_state_dict": flow.state_dict(),
                "noise_policy_state_dict": policy.state_dict(),
                "mean": mean.cpu(), "std": std.cpu(),
                "args": vars(args),
                "fixed_eval_objective": score,
            }
            path = Path(args.save_dir) / f"flow_direct_{step:06d}.pt"
            torch.save(checkpoint, path)
            print(f"Saved: {path}", flush=True)
            if score > best_score:
                best_score = score
                best = Path(args.save_dir) / "best.pt"
                best.unlink(missing_ok=True)
                best.symlink_to(path.name)
    writer.close()


if __name__ == "__main__":
    main()
