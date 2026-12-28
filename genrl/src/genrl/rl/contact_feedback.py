"""Goal-conditioned residual velocity and execution selector for the frozen EMA."""

import torch
from torch import nn


class Residual(nn.Module):
    def __init__(self, context_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(130 + context_dim + 2, 192), nn.SiLU(), nn.Linear(192, 130)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, t, ctx):
        phase = torch.linspace(0, 1, x.size(1), device=x.device)[None, :, None]
        c = torch.cat((t[:, None], ctx), -1)[:, None].expand(-1, x.size(1), -1)
        return 0.35 * torch.tanh(
            self.net(torch.cat((x, c, phase.expand(len(x), -1, -1)), -1))
        )


def selector(dim):
    return nn.Sequential(
        nn.Linear(dim, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1)
    )


@torch.no_grad()
def propose(flow, residual, prefix, geom, ctx, steps, *, stationary_velocity=None):
    x = torch.randn(len(ctx), 10, 130, device=ctx.device)
    x[:, 0] = prefix
    grid = flow.time_grid(steps, x.device, x.dtype)
    # Optional stationary pre-contact object. Follow the noise-to-known path
    # during generation. Leave the measured first frame and human channels intact.
    if stationary_velocity is not None:
        noise = x[:, 1:].clone()
        target = prefix[:, None].clone()
        target[:, :, 127:130] = stationary_velocity
        channels = (slice(62, 71), slice(127, 130))
    for a, b in zip(grid, grid[1:]):
        t = a.expand(len(x))
        v = flow.predict(x, t, geom) + residual(x, t, ctx)
        x[:, 1:] += (b - a) * v[:, 1:]
        if stationary_velocity is not None:
            alpha = (b - grid[0]) / (grid[-1] - grid[0])
            for ch in channels:
                x[:, 1:, ch] = torch.lerp(noise[:, :, ch], target[:, :, ch], alpha)
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite flow output")
    return x


def weighted_fm(flow, residual, samples, geom, context, weight):
    noise = torch.randn_like(samples)
    noise[:, 0] = samples[:, 0]
    t = torch.rand(len(samples), device=samples.device).clamp(
        flow.t_eps, 1 - flow.t_eps
    )
    x = torch.lerp(noise, samples, t[:, None, None])
    with torch.no_grad():
        target = samples - noise - flow.predict(x, t, geom)
    delta = residual(x, t, context)[:, 1:]
    error = (delta - target[:, 1:]).square().mean((1, 2))
    return (weight * error).sum() / weight.sum().clamp_min(
        1e-6
    ) + 0.2 * delta.square().mean()
