"""Robust physical effect readout, conditional on establishing requested contact.

The flow samples a desired response and a clip. The low-level executor only
receives a projection of that clip and the terminal goal. Regress its measured
response from those observable inputs, including bad and partial transitions.
"""

import numpy as np
import torch
from intent_flow import physical_targets
from outcomes import axes, observations, rotate
from torch import nn
from torch.nn import functional as F


def network(dim):
    return nn.Sequential(
        nn.Linear(dim, 96),
        nn.SiLU(),
        nn.Dropout(0.08),
        nn.Linear(96, 64),
        nn.SiLU(),
        nn.Linear(64, 20),
    )


def fit(groups):
    dataset = []
    partial = 0
    for p, y, path in groups:
        rows = np.flatnonzero(y["valid_15"] & y["contact"])
        u, mask, _ = physical_targets(p, y, path, rows, axes(p["task"][rows]))
        dataset.append((observations(p, dim=21)[rows], u, mask))
        partial += int((~y["joint"][rows]).sum())
    x, y, mask = [torch.from_numpy(np.concatenate(t)) for t in zip(*dataset)]
    center = x.mean(0)
    spread = x.std(0).clamp_min(0.012)
    x = ((x - center) / spread).clamp(-4, 4)
    scale = torch.tensor(
        [0.08] * 3
        + [0.18] * 3
        + [0.15, 1.0]
        + [0.14] * 3
        + [0.32] * 3
        + [0.22] * 3
        + [0.45] * 3
    )
    y = y / scale
    states = []
    for seed in [281, 282, 283, 284, 285]:
        torch.manual_seed(seed)
        net = network(x.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.015)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 65)
        for epoch in range(65):
            for i in torch.randperm(len(x)).split(128):
                err = F.smooth_l1_loss(net(x[i]), y[i], reduction="none", beta=0.4)
                loss = err[mask[i]].mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                opt.step()
            sched.step()
        states.append(net.state_dict())
    return dict(
        states=states,
        center=center,
        spread=spread,
        scale=scale,
        rows=len(x),
        partial=partial,
    )


@torch.no_grad()
def predict(p, ck):
    x = torch.from_numpy(observations(p, dim=21))
    x = ((x - ck["center"]) / ck["spread"]).clamp(-4, 4)
    net = network(x.shape[1]).eval()
    estimates = []
    for weights in ck["states"]:
        net.load_state_dict(weights)
        estimates.append(net(x))
    y = (torch.stack(estimates).mean(0) * ck["scale"]).numpy()
    b = axes(p["task"]).transpose(0, 2, 1)
    for j in [0, 8, 14]:
        y[:, j : j + 6] = rotate(y[:, j : j + 6], b)
    y[:, 6] = y[:, 6].clip(0)
    y[:, 7] = y[:, 7].clip(0, 3)
    return y
