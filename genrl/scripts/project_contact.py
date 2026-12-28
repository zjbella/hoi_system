"""Optional bounded pose correction after the differentiable flow solve.

Keep the measured frame and generated stance. Adjust waist, arms and fingers jointly
over the remaining nine frames. This is not a dynamic feasibility certificate.
"""

import argparse

import numpy as np
import torch
import trimesh

from masked_hand_flow import GEN, HOI, Kinematics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="hand_clearance")
    parser.add_argument("--target", default="hand_projected")
    args = parser.parse_args()
    source = GEN / "outputs" / args.source
    out = GEN / "outputs" / args.target
    if source.resolve() == out.resolve():
        raise ValueError("Use a separate output directory")
    out.mkdir(exist_ok=True)
    batches = [dict(np.load(f)) for f in sorted(source.glob("batch_*.npz"))]
    assert len(batches) == 9 and all(len(b["host"]) == 10 for b in batches)
    raw = {k: np.concatenate([x[k] for x in batches]) for k in batches[0]}
    x = torch.tensor(raw["dflow"], device="cuda")
    center = torch.tensor(raw["center"], device="cuda")
    active = torch.tensor(raw["active"], device="cuda")
    fk = Kinematics(
        dict(np.load(HOI / "outputs/generated_motion_novel_reconstruct.npz")), "cuda"
    )
    boxes = trimesh.load(
        HOI / "data/objects/smalltable/smalltable.obj", force="mesh"
    ).split(only_watertight=False)
    bounds = torch.tensor(
        np.stack([part.bounds for part in boxes]), device="cuda", dtype=torch.float32
    )
    mid = bounds.mean(1)
    half = (bounds[:, 1] - bounds[:, 0]) / 2

    def obstruction(points, radius):
        delta = (points[..., None, :] - mid).abs() - half
        sdf = delta.clamp_min(0).norm(dim=-1) + delta.amax(-1).clamp_max(0.0)
        cost = (radius - sdf).relu().square().amax(-1)
        return cost.mean((1, 2)) + 0.2 * cost.amax((1, 2))

    mask = torch.tensor(
        [not any(p in n for p in ("hip", "knee", "ankle")) for n in fk.names],
        device="cuda",
    )
    delta = torch.nn.Parameter(torch.zeros_like(x[:, 1:, :53]))
    solver = torch.optim.Adam([delta], lr=0.012)
    best = torch.full((len(x),), torch.inf, device="cuda")
    result = x.clone()
    for i in range(111):
        q = (x[:, 1:, :53] + 0.45 * (delta / 0.45).tanh() * mask).clamp(
            fk.limits[:, 0], fk.limits[:, 1]
        )
        y = torch.cat((q, x[:, 1:, 53:]), dim=-1)
        fingers, forearms, hands = fk(y, True)
        gap = (
            (fingers[:, -1].reshape(-1, 2, 6, 3) - center[:, :, None])
            .norm(dim=-1)
            .amin(-1)
        )
        position = (gap.square() * active).sum(1)
        safety = obstruction(forearms, 0.038) + obstruction(hands, 0.013)
        target = q - x[:, 1:, :53]
        smooth = (
            torch.cat([torch.zeros_like(q[:, :1]), target], 1)
            .diff(dim=1)
            .square()
            .mean((1, 2))
        )
        energy = (
            position + 28 * safety + 0.4 * smooth + 0.035 * target.square().mean((1, 2))
        )
        assert torch.isfinite(energy).all()
        with torch.no_grad():
            result[energy < best, 1:] = y[energy < best]
            best = torch.minimum(best, energy)
        if i % 25 == 0:
            print(i, float(energy.detach().mean()), flush=True)
        solver.zero_grad()
        energy.sum().backward()
        solver.step()
    result[:, 1:, 71:124] = 10 * result[:, :, :53].diff(dim=1)
    assert torch.equal(result[:, 0], x[:, 0])
    for i in range(0, len(x), 10):
        batch = {k: v[i : i + 10] for k, v in raw.items()}
        batch["dflow"] = result[i : i + 10].cpu().numpy()
        np.savez_compressed(out / f"batch_{i}.npz", **batch)


if __name__ == "__main__":
    main()
