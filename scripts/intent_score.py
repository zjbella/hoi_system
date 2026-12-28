"""Estimate contact, goal, and sustained joint success for the frozen executor.
The old scorer provides frozen features. No trailing frames or rollout labels
are observable by this model at deployment.
"""

import numpy as np
import torch
from outcomes import axes, columns, infer, observations, rotate
from torch import nn
from torch.nn import functional as F

LABELS = ("settled_joint", "hold", "end", "goal", "request", "unsafe")


def targets(y):
    joint = y["settled_joint"]
    unsafe = y["fall"] | y["dropped"] | y["tipped"] | y["lost_lift"]
    return columns(
        joint,
        joint & y["aligned_stable"],
        joint & y["aligned_end"],
        y["goal"],
        y["settled_request"],
        unsafe,
    )


def features(p, old):
    # Center offsets relative to goal direction, plus frozen actor-specific priors.
    task = p["task"]
    b = axes(task)
    c = rotate(p["center"], b).reshape(-1, 2, 3)
    delta = rotate(task[:, -9:-6], b)
    direction = delta / np.linalg.norm(delta, axis=-1, keepdims=True).clip(0.05)
    reach = np.linalg.norm(p["center"] - task[:, None, 53:56], axis=-1)
    return columns(
        observations(p, dim=21),
        reach,
        c * direction[:, None],
        (c * direction[:, None]).sum(-1),
        old["events"],
        old["utility"],
        old["uncertainty"],
    )


def model(n):
    return nn.Sequential(
        nn.Linear(n, 80),
        nn.SiLU(),
        nn.Dropout(0.12),
        nn.Linear(80, 48),
        nn.SiLU(),
        nn.Linear(48, len(LABELS)),
    )


def train(parent, sets, epochs=60):
    """Listwise selection on each task plus paired comparisons holding mode fixed."""
    x = torch.from_numpy(
        np.concatenate([features(p, infer(p, parent)) for p, y in sets])
    )
    y = torch.from_numpy(np.concatenate([targets(y) for p, y in sets]))
    mu = x.mean(0)
    sigma = x.std(0).clamp_min(0.012)
    x = ((x - mu) / sigma).clamp(-4, 4)
    # Train + replay have 4 candidates. Original small HER verification is
    # independent single trials and contributes to classification and pairing.
    count = sum(len(p["host"]) for p, _ in sets[:2])
    assert all(
        np.array_equal(p["lane"], np.arange(len(p["host"])) % 4) for p, _ in sets[:2]
    )
    pairs = []
    offset = len(sets[0][0]["host"])
    for p, _ in sets[1:]:
        src = p.get("source", p.get("source_row"))
        pairs.extend(zip(src, offset + np.arange(len(src))))
        offset += len(src)
    pairs = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)
    if len(pairs):
        pairs = pairs[(y[pairs[:, 0], :2] != y[pairs[:, 1], :2]).any(-1)]
    group = torch.arange(count).view(-1, 4)
    states = []
    for seed in [31, 53, 79, 97, 109]:
        torch.manual_seed(seed)
        f = model(x.shape[1])
        opt = torch.optim.AdamW(f.parameters(), lr=0.002, weight_decay=0.025)
        for ep in range(epochs):
            for g in torch.randperm(len(group)).split(48):
                rows = group[g]
                scores = f(x[rows])
                label = y[rows]
                bc = F.binary_cross_entropy_with_logits(scores, label)
                rank = (
                    -(
                        F.log_softmax(scores[:, :, :2], dim=1)
                        * torch.softmax(2 * label[:, :, :2], dim=1)
                    )
                    .sum(1)
                    .mean()
                )
                loss = bc + 0.15 * rank
                if len(pairs):
                    i = pairs[torch.randint(len(pairs), (32,))]
                    z = f(x[i])[:, :, :2]
                    diff = y[i[:, 0], :2] - y[i[:, 1], :2]
                    loss = (
                        loss
                        + 0.08
                        * (F.softplus(-diff * (z[:, 0] - z[:, 1])) * diff.abs()).mean()
                    )
                if len(y) > count:
                    loss = loss + 0.02 * F.binary_cross_entropy_with_logits(
                        f(x[count:]), y[count:]
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(f.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
        states.append(f.state_dict())
    return dict(
        parent,
        rerank=dict(
            mu=mu,
            sd=sigma,
            states=states,
            labels=LABELS,
            trials=len(x),
            contrasts=len(pairs),
            epochs=epochs,
        ),
    )


@torch.no_grad()
def predict(p, old, ck):
    x = torch.from_numpy(features(p, old))
    x = ((x - ck["mu"]) / ck["sd"]).clamp(-4, 4)
    f = model(x.shape[1]).eval()
    probs = []
    for state in ck["states"]:
        f.load_state_dict(state)
        probs.append(f(x).sigmoid())
    probs = torch.stack(probs).numpy()
    weights = np.array([1.7, 1.3, 0.5, 0.18, 0.20, -0.45], "f")
    s = probs @ weights
    return dict(
        old, success_prob=probs.mean(0), utility=s.mean(0), uncertainty=s.std(0)
    )
