"""Compare a score post-trained checkpoint on paired, unseen initial conditions."""
import argparse
from pathlib import Path

import numpy as np
import torch

from generator_eval_common import load_generator, load_windows, object_shape_table, reference_shim, sample_windows
from genrl.data.segments import OBJECT_POS, position_velocity_consistency
from genrl.rl.motion_prior import MotionPrior


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained", required=True)
    p.add_argument("--posttrained", required=True)
    p.add_argument("--score", required=True)
    p.add_argument("--weave-root", default="remote_weave")
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--seed", type=int, default=9182)
    args = p.parse_args()
    device = torch.device("cuda")
    base, _, saved = load_generator(args.pretrained, device)
    post, _, _ = load_generator(args.posttrained, device)
    mean, std = (torch.as_tensor(saved[k], device=device) for k in ("mean", "std"))
    root = reference_shim(args.weave_root, "train", ["smalltable"], workdir="/tmp/score_posttrain_eval")
    raw, _, _, names, _ = load_windows(root, "train", ["smalltable"])
    geom = object_shape_table(Path(args.weave_root), np.asarray(names)).to(device)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    ids = torch.randperm(len(raw), generator=rng, device=device)[:args.count]
    x = (raw.to(device)[ids] - mean) / std
    prefix, geom = x[:, :1], geom[ids]
    source = torch.randn(x.shape, generator=rng, device=device)
    score = MotionPrior.load(args.score, device)
    score.probes.copy_(torch.randn(score.probes.shape, generator=rng, device=device))
    for name, model in (("pretrained", base), ("posttrained", post)):
        generated = sample_windows(model, prefix, geom, x.shape[1], 16, args.seed, source)
        physical = generated * std + mean
        drift = (physical[:, 1:, OBJECT_POS] - physical[:, :1, OBJECT_POS]).norm(dim=-1).mean()
        print(name, "unseen_probe_score", score(physical).mean().item(),
              "object_drift_m", drift.item(),
              "consistency", position_velocity_consistency(physical, fps=10), flush=True)


if __name__ == "__main__":
    main()
