"""Training-only approach prior. Use the table's four approximate yaw symmetries."""

import torch
from genrl.data.segments import _rot6d_to_matrix_torch as rot


def flat(r):
    return r[..., :2].transpose(-1, -2).flatten(-2)


def build(ctx, x, events, train, turn):
    candidates = []
    for R in turn:
        # Row vectors in the initial object frame. Rotate robot, object changes and effect coherently.
        a = x[train].clone()
        a[..., 53:56] = a[..., 53:56] @ R
        a[..., 56:62] = flat(R.T @ rot(a[..., 56:62]))
        a[..., 62:65] = a[..., 62:65] @ R
        a[..., 65:71] = flat(R.T @ rot(a[..., 65:71]) @ R)
        c = ctx[train]
        key = torch.cat(
            [c[:, 53:56] @ R, c[:, -9:-6] @ R, flat(R.T @ rot(c[:, -6:]) @ R)], 1
        )
        candidates.append((a, key, events[train]))
    return dict(
        zip(("poses", "keys", "time"), [torch.cat(v) for v in zip(*candidates)])
    )


def anchor(x, ctx, support, rank, amount=0.40):
    key = support["keys"]

    def unit(a):
        return torch.nn.functional.normalize(a, dim=-1)

    def dist(a, b):
        return (a[:, None] - b).square().sum(-1)

    cost = dist(unit(ctx[:, 53:55]), unit(key[:, :2])) * 2.0
    cost += (
        dist(ctx[:, -9:-7], key[:, 3:5]) * 0.35 + dist(ctx[:, -7:-6], key[:, 5:6]) * 4.0
    )
    cost += dist(ctx[:, -6:], key[:, 6:]) * 0.35
    # Neighbor diversity: discard near-duplicate terminal hand configurations.
    indices = []
    for _ in range(int(rank.max()) + 1):
        j = cost.argmin(-1)
        indices.append(j)
        offset = support["poses"][:, 9, :56]
        cost = cost + 4.0 * torch.exp(-dist(offset[j], offset) / 1.8)
        cost.scatter_(1, j[:, None], 1e5)
    best = torch.stack(indices, 1).gather(1, rank[:, None]).flatten()
    prior = support["poses"][best]
    # Shrink extrapolations in posture space rather than averaging two world-frame hands.
    delta = x - prior
    cap = x.new_full((71,), 0.16)
    cap[53:56] = 0.04
    cap[56:62] = 0.10
    cap[62:] = 0.025
    y = prior + amount * cap * torch.tanh(delta / cap)
    return y, support["time"][best]
