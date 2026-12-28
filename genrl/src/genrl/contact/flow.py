"""Masked residual flow training and source-noise optimization."""

import itertools

import torch
from torch import nn

from genrl.data.segments import compose_rotation_anchor, project_rot6d


def stance_channels(names, device):
    leg = torch.tensor(
        [any(k in name for k in ("hip", "knee", "ankle")) for name in names],
        device=device,
    )
    known = torch.zeros(130, dtype=torch.bool, device=device)
    known[:53] = known[71:124] = leg
    known[53:62] = True
    known[124:127] = True
    return known


def surface_gap(pos, mid, half):
    delta = (pos[..., None, :] - mid).abs() - half
    return (delta.clamp_min(0).norm(dim=-1) + delta.amax(-1).clamp_max(0)).amin(
        (-1, -2)
    )


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(130 * 3 + 10, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 130),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, t, cond, known, mask):
        u = torch.linspace(0, 1, 10, device=x.device)[None, :, None].expand(
            len(x), -1, -1
        )
        return self.net(
            torch.cat(
                (
                    x,
                    known * mask,
                    mask.float(),
                    u,
                    torch.cat([t[:, None], cond], 1)[:, None].expand(-1, 10, -1),
                ),
                2,
            )
        )


def condition(center, hand):
    return torch.cat(
        [center / 0.2 * hand[..., None], hand[..., None].float()], -1
    ).flatten(1)


def fit(flow, geom, x1, centers, active, tr, stance, updates):
    device = x1.device
    adapter = Adapter().to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=0.001)
    for step in range(updates):
        ids = tr[torch.randint(len(tr), (48,), device=device)]
        y = x1[ids]
        noise = torch.randn_like(y)
        # Partial channel/time constraints are sampled anew for every batch.
        mask = torch.zeros_like(y, dtype=torch.bool)
        mask[:, 0] = True
        obj = torch.rand(len(y), 10, 1, device=device) < torch.rand(
            len(y), 1, 1, device=device
        )
        mask[:, :, 62:71] |= obj
        mask[:, :, 127:] |= obj
        mask[:, 1:, :53] |= torch.rand_like(y[:, 1:, :53]) < 0.04
        mask |= (torch.rand(len(y), 1, 1, device=device) < 0.5) & stance[None, None]
        hands = active[ids] & (torch.rand(len(y), 2, device=device) > 0.2)
        cond = condition(centers[ids], hands)
        t = torch.rand(len(y), device=device).clamp(0.001, 0.999)
        x = torch.where(mask, y, torch.lerp(noise, y, t[:, None, None]))
        with torch.no_grad():
            base = flow.predict(x, t, geom.expand(len(y), -1))
        pred = adapter(x, t, cond, y, mask)
        loss = ((base + pred - y + noise).square() * (~mask)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            print("masked FM", step, float(loss.detach()), flush=True)

    return adapter.eval().requires_grad_(False)


def generate(
    flow,
    adapter,
    geom,
    x1,
    centers,
    active,
    stance,
    mean,
    std,
    anchor,
    fk,
    bounds,
    h,
    req,
    noise0,
    *,
    pin_stance=True,
    steps=12,
    refine=25,
):
    """Optimize noise only. The frozen solver sees no donor joint coordinates."""
    mid = bounds.mean(1)
    half = (bounds[:, 1] - bounds[:, 0]) / 2

    def contact_cost(p, r):
        delta = (p[..., None, :] - mid).abs() - half
        signed = delta.clamp_min(0).norm(dim=-1) + delta.amax(-1).clamp_max(0.0)
        return (r - signed).relu().amax((-1, -2)).square().mean(1)

    known = x1[h, :1].expand(-1, 10, -1).clone()
    known[:, 1:, 127:130] = -mean[..., 127:130] / std[..., 127:130]
    mask = torch.zeros_like(known, dtype=torch.bool)
    mask[:, 0] = True
    mask[:, :, 62:71] = True
    mask[:, :, 127:130] = True
    cond = condition(centers[req], active[req])
    grid = flow.time_grid(steps, known.device, known.dtype)
    if pin_stance:
        mask |= stance[None, None, :]
        known[..., stance] = x1[h][..., stance]
    init = noise0

    def sample(noise, partial):
        x = torch.where(mask, known, noise)
        for a, b in itertools.pairwise(grid):
            t = a.expand(len(h))
            v = flow.predict(x, t, geom.expand(len(h), -1))
            if partial:
                v = v + adapter(x, t, cond, known, mask)
            x = torch.where(mask, known, x + (b - a) * v)
        return x

    def project(x):
        q = x[..., :53].clamp(fk.limits[:, 0], fk.limits[:, 1])
        # Keep the measured initial condition. Retain the original velocity channels.
        q = torch.cat([x[:, :1, :53], q[:, 1:]], 1)
        return torch.cat([q, x[..., 53:]], -1)

    def cost(x):
        fingers, arm, palm = fk(project(x), True)
        penalty = 120 * contact_cost(arm, 0.04) + 200 * contact_cost(palm, 0.012)
        pos = fingers[:, -1].reshape(len(h), 2, 6, 3)
        dist = (pos - centers[req][:, :, None]).norm(dim=-1).amin(2)
        error = (dist * active[req]).sum(1) / active[req].sum(1)
        maximum = (dist * active[req]).amax(1)
        q = x[..., :53]
        lo, hi = fk.limits.unbind(-1)
        excess = ((lo - q).relu() + (q - hi).relu()).square().mean((1, 2))
        acc = q.diff(n=2, dim=1).square().mean((1, 2))
        # For inactive hands the requested center is unspecified. Use table distance instead.
        inactive = ((0.045 - surface_gap(pos, mid, half)).relu() * ~active[req]).sum(1)
        penalty = penalty + inactive

        return error, maximum, excess, acc, penalty

    with torch.no_grad():
        rawbase = sample(init, False)
        masked = sample(init, True)
    noise = nn.Parameter(init.clone())
    solver = torch.optim.Adam([noise], lr=0.035)
    best = torch.full((len(h),), torch.inf, device=x1.device)
    for it in range(refine + 1):
        velocity_sample = sample(noise, True)
        refined = compose_rotation_anchor(velocity_sample * std + mean, anchor[h])
        err, mx, excess, acc, collision = cost(refined)
        objective = (
            err
            + 0.4 * mx
            + collision
            + 20 * excess
            + 0.2 * acc
            + 0.03 * (noise - init).square().mean((1, 2))
        )
        assert torch.isfinite(objective).all()
        with torch.no_grad():
            if not it:
                result = velocity_sample.detach().clone()
            result[objective < best] = velocity_sample.detach()[objective < best]
            best = torch.minimum(best, objective.detach())
        if it == refine:
            break
        solver.zero_grad()
        objective.sum().backward()
        assert torch.isfinite(noise.grad).all()
        solver.step()

    def decode(y):
        absolute = compose_rotation_anchor(project_rot6d(y * std + mean), anchor[h])
        return project(absolute)

    return decode(rawbase), decode(masked), decode(result), result * std + mean
