"""Rank contact proposals for one frozen policy. No physics rollout at inference."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from feedback_cycle import digest
from generate import load
from hindsight import check_train
from intent_replay import check
from intent_score import targets
from outcomes import axes, columns, group_ids, infer, observations, read, rotate
from torch import nn
from torch.nn import functional as F


def features(p, prior, execution):
    # Only the candidate's own requested hand geometry and past approach are
    # available, not the executor's actual post-contact hand or table motion.
    from intent_execution import predict as response

    t = p["task"]
    b = axes(t)
    center = p["center"]
    last = p["detail"].reshape(-1, 2, 3, 33)[:, :, -1]
    fingers = last[:, :, 6:24].reshape(-1, 2, 6, 3)
    offset = fingers - center[:, :, None]
    # Gap to horizontal faces, nearest rim and extent of the finger span.
    mid = np.array([0.000812, -0.001003, -0.01437], "f")
    half = np.array([0.17848, 0.18399, 0.01563], "f")
    d = np.abs(fingers - mid) - half
    rim = d[..., :2].max(-1)
    height = fingers[..., 2] - mid[2]
    opposition = fingers[:, :, :2].mean(2) - fingers[:, :, 2:].mean(2)
    velocity = p["path"][:, -1] - p["path"][:, -3]
    x = [
        observations(p, dim=21),
        prior["success_prob"],
        prior["events"],
        prior["uncertainty"],
        rotate(last[:, :, 3:6], b),
        rotate(opposition, b),
        rotate(velocity, b),
        rotate(offset.mean(2), b),
        rotate(offset[:, :, 1], b),
        height[:, :, 1],
        height[:, :, 2:].mean(2),
        rim.min(2),
        rim.max(2),
        (height.max(2) - height.min(2)),
        np.linalg.norm(offset, axis=3).min(2),
        p["penetration"],
        p["miss"],
    ]
    if execution is not None:
        effect = response(p, execution)
        disp = t[:, -9:-6]
        towards = disp / np.linalg.norm(disp, axis=1, keepdims=True).clip(0.05)
        x.extend([effect[:, 6:8], effect[:, 6] - np.maximum(disp[:, 2], 0)])
        for j in (8, 14):
            a = effect[:, j : j + 3]
            x.extend(
                [
                    rotate(effect[:, j : j + 6], b),
                    (towards * a).sum(1),
                    np.linalg.norm(disp - a, axis=1),
                ]
            )
    return columns(*x)


def net(dim):
    return nn.Sequential(
        nn.Linear(dim, 96),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(96, 48),
        nn.SiLU(),
        nn.Linear(48, 10),
    )


def fit(p, y, base, execution, epochs=42, *, preview=None):
    check_train(p)
    grid = group_ids(p)
    assert grid.shape[1] == 4
    truth = columns(
        targets(y),
        y["first_region"],
        y["aligned"],
        y["precontact_motion"] <= 0.05,
        y["contact"],
    )
    x = torch.from_numpy(features(p, infer(p, base), execution))
    assert torch.isfinite(x).all()
    mu = x.mean(0)
    sd = x.std(0).clamp_min(0.008)
    x = ((x - mu) / sd).clamp(-4, 4)
    labels = torch.from_numpy(truth)
    group = torch.from_numpy(grid)
    states = []
    for seed in [43, 67, 73, 97, 107, 113, 127]:
        torch.manual_seed(seed)
        f = net(x.shape[1])
        opt = torch.optim.AdamW(f.parameters(), lr=0.002, weight_decay=0.025)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for _ in range(epochs):
            for idx in torch.randperm(len(group)).split(40):
                rows = group[idx]
                gt = labels[rows]
                z = f(x[rows])
                # Score each row independently at deployment. Compare only rows
                # with the same goal, start, mass and handover clock in training.
                loss = F.binary_cross_entropy_with_logits(z, gt)
                for j, weight in [(0, 0.70), (1, 0.24), (4, 0.20)]:
                    v = z[:, :, j]
                    cmp = gt[:, :, j, None] > gt[:, None, :, j]
                    pairs = F.softplus(v[:, None, :] - v[:, :, None])
                    loss = loss + weight * (pairs * cmp).sum() / cmp.sum().clamp_min(1)
                if preview is not None:
                    from preview_distill import decision_loss

                    loss = loss + 0.40 * decision_loss(z, preview, idx)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(f.parameters(), 1, error_if_nonfinite=True)
                opt.step()
            sch.step()
        states.append(f.state_dict())
    return dict(
        states=states,
        mu=mu,
        sd=sd,
        execution=execution,
        family=torch.tensor(np.unique(p["family"])),
        rows=len(x),
        epochs=epochs,
    )


@torch.no_grad()
def predict(p, prior, rank):
    x = torch.from_numpy(features(p, prior, rank["execution"]))
    x = ((x - rank["mu"]) / rank["sd"]).clamp(-4, 4)
    f = net(x.shape[1]).eval()
    pred = []
    for state in rank["states"]:
        f.load_state_dict(state)
        pred.append(f(x).sigmoid())
    z = torch.stack(pred).numpy()
    # First priority strict success. Keep a smaller preference for holding.
    utility = z[:, :, :6] @ np.array([3.0, 0.65, 0.25, 0.08, 0.14, -0.35], "f")
    return dict(
        prior,
        success_prob=z[:, :, :6].mean(0),
        utility=utility.mean(0),
        uncertainty=utility.std(0),
    )


def train(root, base):
    d = root / "train"
    p, y = check(d)
    info = read(d / "choices.npz")
    assert info["scorer_sha"] == digest(base / "effects.pt") and info[
        "flow_sha"
    ] == digest(base / "response_flow.pt")
    old = load(base / "effects.pt")
    execution = load(base / "execution.pt")
    assert old["actor"] == str(p["policy"]) and execution["actor_sha"] == digest(
        Path(old["actor"])
    )
    out = root / "updated"
    out.mkdir(exist_ok=True)
    for file in ["execution.pt", "response_flow.pt"]:
        shutil.copyfile(base / file, out / file)
    for key, head in [("effects", execution), ("without_effect", None)]:
        rank = fit(p, y, old, head)
        torch.save(dict(old, rank=rank), out / (key + ".pt"))
        print(key, rank["rows"], rank["epochs"], flush=True)
    (out / "training.json").write_text(
        json.dumps(
            dict(
                parent=str(base),
                training_sha=digest(d / "wrist.npz"),
                rows=rank["rows"],
                epochs=rank["epochs"],
                family=rank["family"].tolist(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("--base", type=Path, default=Path("outputs/intent28/updated"))
    torch.set_num_threads(3)
    train(**vars(a.parse_args()))
