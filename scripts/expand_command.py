"""Exact linear embedding for the 33→195 width ablation, before any PPO.

Mode channels are last in both the GRU input MLP and the conditioning MLP.
The extra 180 detailed channels contain a linear encoding of the compact
18-dimensional tail. Expand *only* their first layers with the adjoint map.
Teacher, actor, critic and all non-mode weights remain byte-identical.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

EPS = 1.0e-5


def encode(detail, centers):
    d = detail.unflatten(-1, (3, 33))
    w = d[..., :3]
    f = d[..., 6:24].unflatten(-1, (6, 3))
    weight = torch.exp(-(f - centers[:, :, None, None]).norm(dim=-1) / 0.055)
    wide = torch.cat((d[..., :6], (f - w.unsqueeze(-2)).flatten(-2), weight), -1)
    last = f[:, :, -1]
    axis = torch.nn.functional.normalize(last.mean(-2) - w[:, :, -1], dim=-1)
    compact = torch.cat(
        (
            axis,
            last[:, :, :2].mean(-2) - last[:, :, 2:].mean(-2),
            w[:, :, -1] - w[:, :, -2],
        ),
        -1,
    )
    return wide.flatten(1), compact.flatten(1)


def projection(x):
    t = x.reshape(-1, 2, 3, 30)
    f = t[:, :, -1, 6:24].reshape(-1, 2, 6, 3)
    axis = t[:, :, -1, 3:6]
    return torch.cat(
        (
            axis,
            f[:, :, :2].mean(-2) - f[:, :, 2:].mean(-2),
            t[:, :, -1, :3] - t[:, :, -2, :3],
        ),
        -1,
    ).flatten(1)


def basis(d):
    p = np.load(d)
    ok = (p["split"] == 0) & (p["lane"] >= 2)
    assert (p["host"][ok] // 5 % 5 > 1).all() and p["active"][ok].all()
    wide, compact = encode(
        torch.as_tensor(p["detail"][ok]), torch.as_tensor(p["center"][ok])
    )
    proj = projection(torch.eye(180))
    torch.testing.assert_close(wide @ proj, compact, atol=3.0e-5, rtol=1.0e-5)
    return wide, proj


def expand(state, stats):
    assert state["in_keys"][-2] == "mode"
    pre = state["preproc"]
    prefix = "module." + str(state["in_keys"].index("mode")) + ".module."
    avg = pre[prefix + "sum"]
    sq = pre[prefix + "ssq"]
    assert len(avg) == 33
    mean = avg[15:]
    sd = (sq[15:] - mean.square()).clamp_min(EPS).sqrt()
    x, P = stats
    # Match the projected mean, then absorb changed normalization into the
    # replacement columns. No input-dependent or bias changes are necessary.
    m = x.mean(0)
    m += (mean - m @ P) @ torch.linalg.pinv(P)
    torch.testing.assert_close(m @ P, mean, atol=2e-6, rtol=1e-5)
    ss = x.var(0, unbiased=False).clamp_min(EPS) + m.square()
    wide_sd = (ss - m.square()).clamp_min(EPS).sqrt()
    pre[prefix + "sum"] = torch.cat([avg[:15], m])
    pre[prefix + "ssq"] = torch.cat([sq[:15], ss])
    if "mode" in state["obs_transforms"]:
        sym = state["obs_transforms"]["mode"]
        sym["perm"] = torch.cat(
            [
                sym["perm"][:15],
                sym["perm"].new_tensor([*range(105, 195), *range(15, 105)]),
            ]
        )
        sym["signs"] = torch.cat(
            [
                sym["signs"][:15],
                sym["signs"].new_tensor(([1.0, -1.0, 1.0] * 8 + [1.0] * 6) * 6),
            ]
        )
        assert (sym["perm"][sym["perm"].long()] == torch.arange(195)).all()
    stats = []
    for name in (
        "encoder_student",
        "encoder_student_ema",
        "encoder_condition",
        "teacher_obs",
        "student_obs",
    ):
        for k, w in list(state[name].items()):
            if not torch.is_tensor(w) or w.ndim != 2 or w.size(1) not in (845, 114):
                continue
            assert k.endswith(("mlp.0.weight", "layers.0.weight"))
            nw = (w[:, -18:] / sd) @ P.T * wide_sd
            lhs = ((x @ P - mean) / sd) @ w[:, -18:].T
            rhs = ((x - m) / wide_sd) @ nw.T
            torch.testing.assert_close(lhs, rhs, atol=2e-5, rtol=1e-5)
            state[name][k] = torch.cat([w[:, :-18], nw], 1)
            stats.append(float((lhs - rhs).abs().max()))
    assert len(stats) == 6, len(stats)
    print(
        "Expanded",
        len(stats),
        "first-layer tensors; maximum preactivation difference",
        max(stats),
    )
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--train-pool", type=Path, default=Path("outputs/support01/pool.npz")
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(3)
    data = torch.load(args.source, weights_only=False, map_location="cpu")
    data["policy"] = expand(data["policy"], basis(args.train_pool))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.output)
