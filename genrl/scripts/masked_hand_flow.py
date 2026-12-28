"""Partial constraints on a frozen genrl EMA plus differentiable source optimization.
Pilot on smalltable, ten pre-contact frames. No execution labels or follow-up frames at inference.
"""

import argparse
import itertools
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from genrl.data.geometry import object_shape_table
from genrl.data.segments import _rot6d_to_matrix_torch as rotation
from genrl.data.segments import (
    compose_rotation_anchor,
    make_rotations_relative,
)
from genrl.train_common import build_model
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
from torch import nn

GEN = Path(__file__).resolve().parents[1]
HOI = GEN.parent / "hoi_hand"


class Kinematics:
    """Differentiable joint transforms from the actual G1 MJCF."""

    def __init__(self, z, device):
        m = mj.MjModel.from_xml_path(
            str(next((GEN / "assets/unitree_g1").glob("*.xml")))
        )
        self.model = m
        self.index = [m.joint(str(n)).id for n in z["joint_names"]]
        self.fingers = [m.body(str(n)).id for n in z["contact_body_names"]]

        def tensor(x):
            return torch.as_tensor(x, dtype=torch.float32, device=device)

        self.limits = tensor(m.jnt_range[self.index])
        self.body_rot = tensor(
            Rotation.from_quat(m.body_quat[:, [1, 2, 3, 0]]).as_matrix()
        )
        self.body_pos = tensor(m.body_pos)
        self.parent = m.body_parentid.tolist()
        self.pelvis = m.body("pelvis").id
        self.axes = tensor(m.jnt_axis[self.index])
        self.xyz = tensor(m.jnt_pos[self.index])
        self.joints = {int(m.jnt_bodyid[j]): i for i, j in enumerate(self.index)}
        assert len(self.joints) == 53
        self.names = z["joint_names"]

    def __call__(self, x, clearance=False):
        a = x[..., :53]
        ux, uy, uz = self.axes.unbind(-1)
        o = torch.zeros_like(ux)
        skew = torch.stack((o, -uz, uy, uz, o, -ux, -uy, ux, o), -1).view(-1, 3, 3)
        r = (
            torch.eye(3, device=x.device)
            + torch.sin(a)[..., None, None] * skew
            + (1 - torch.cos(a))[..., None, None] * (skew @ skew)
        )
        R = {self.pelvis: rotation(x[..., 56:62])}
        P = {self.pelvis: x[..., 53:56]}
        for j in range(self.pelvis + 1, len(self.parent)):
            p = self.parent[j]
            if p not in R:
                continue
            w = R[p] @ self.body_rot[j]
            loc = P[p] + R[p] @ self.body_pos[j]
            if j in self.joints:
                q = self.joints[j]
                R[j] = w @ r[..., q, :, :]
                P[j] = loc + (w - R[j]) @ self.xyz[q]
            else:
                R[j], P[j] = w, loc
        fingers = torch.stack([P[j] for j in self.fingers], -2)
        objrot = rotation(x[..., 65:71])

        def local(pt):
            return (pt - x[..., None, 62:65]) @ objrot

        if not clearance:
            return local(fingers)
        wrists = torch.stack(
            [
                P[self.model.body(side + "_wrist_yaw_link").id]
                for side in ("left", "right")
            ],
            -2,
        )
        elbows = torch.stack(
            [P[self.model.body(side + "_elbow_link").id] for side in ("left", "right")],
            -2,
        )
        t = torch.linspace(0.0, 1.0, 12, device=x.device)[:, None]
        arm = torch.lerp(wrists.unsqueeze(-2), elbows.unsqueeze(-2), t).flatten(-3, -2)
        palm = torch.lerp(
            wrists.repeat_interleave(6, -2).unsqueeze(-2), fingers.unsqueeze(-2), t
        ).flatten(-3, -2)
        return local(fingers), local(arm), local(palm)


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=600)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--refine", type=int, default=25)
    p.add_argument("--clearance", action="store_true")
    p.add_argument(
        "--base-guidance",
        action="store_true",
        help="During noise optimization only, use the frozen flow without the adapter. Still fit the adapter to preserve identical RNG draws and reference samples.",
    )
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2))
    torch.manual_seed(args.seed)
    device = "cuda"
    z = dict(np.load(HOI / "outputs/generated_motion_novel_reconstruct.npz"))
    ckpt = next(GEN.glob("outputs/flow_matching-unet-geom/*/checkpoints/last.pt"))
    import hashlib

    assert hashlib.file_digest(ckpt.open("rb"), "sha256").hexdigest() == str(
        z["checkpoint_sha256"]
    )
    saved = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    flow = build_model(OmegaConf.create(saved["config"]))
    flow.load_state_dict(saved["ema"])
    flow = flow.to(device).eval().requires_grad_(False)
    geom = (
        object_shape_table(HOI / "data", np.array(["smalltable"]))[0]
        .to(device)
        .reshape(1, -1)
    )

    def tensor(v):
        return torch.as_tensor(v, dtype=torch.float32, device=device)

    mean, std = saved["mean"].to(device), saved["std"].to(device)
    raw = tensor(z["generated_features"])
    rel, anchor = make_rotations_relative(raw)
    x1 = (rel - mean) / std
    fk = Kinematics(z, device)
    import trimesh

    boxes = trimesh.load(
        HOI / "data/objects/smalltable/smalltable.obj", force="mesh"
    ).split(only_watertight=False)
    bounds = tensor(np.stack([part.bounds for part in boxes]))
    mid = bounds.mean(1)
    half = (bounds[:, 1] - bounds[:, 0]) / 2

    def contact_cost(p, r):
        delta = (p[..., None, :] - mid).abs() - half
        signed = delta.clamp_min(0).norm(dim=-1) + delta.amax(-1).clamp_max(0.0)
        return (r - signed).relu().amax((-1, -2)).square().mean(1)

    fingers = fk(raw[:, -1])
    diff = (fingers - tensor(z["contact_pos_obj"])).norm(dim=-1)
    print("FK vs bank mean/max m", float(diff.mean()), float(diff.max()), flush=True)
    assert float(diff.max()) < 0.01
    active = tensor(z["contact_mask"]).reshape(-1, 2, 6)
    centers = (fingers.view(-1, 2, 6, 3) * active[..., None]).sum(2) / active.sum(
        2, keepdim=True
    ).clamp_min(1)
    surface = tensor(np.load(HOI / "data/objects/smalltable/surface.npy")).reshape(
        -1, 3
    )
    centers = torch.cat(
        [
            surface[torch.cdist(a, surface).argmin(1)]
            for a in centers.flatten(0, 1).split(64)
        ]
    ).reshape(-1, 2, 3)
    active = active.any(-1)
    fam = np.array([n.rsplit("_v", 1)[0] for n in z["motion_names"]])
    held = np.isin(fam, np.unique(fam)[::5])
    tr = torch.tensor(np.where(~held)[0], device=device)
    test = np.where(held)[0]
    adapter = Adapter().to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=0.001)

    def condition(center, hand):
        return torch.cat(
            [center / 0.2 * hand[..., None], hand[..., None].float()], -1
        ).flatten(1)

    for step in range(args.updates):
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
    torch.save(
        {
            "adapter": adapter.state_dict(),
            "train": tr.cpu(),
            "eval": torch.tensor(test),
            "seed": args.seed,
        },
        out / "adapter.pt",
    )
    adapter.requires_grad_(False).eval()
    # Donor centers only, no donor trajectory, joint or root pose at sampling time.
    donor = []
    for i in test:
        same = (active == active[i]).all(1)
        delta = ((centers - centers[i]).norm(dim=-1) * active[i]).amax(-1)
        valid = same & (delta > 0.16) & torch.as_tensor(~held, device=device)
        assert valid.any()
        donor.append(int(delta.masked_fill(~valid, torch.inf).argmin()))
    hosts = np.repeat(test, 2)
    requests = np.stack([test, np.array(donor)], 1).flatten()
    records = []

    def generate_batch(start):
        h = hosts[start : start + 10]
        req = requests[start : start + 10]
        known = x1[h, :1].expand(-1, 10, -1).clone()
        known[:, 1:, 127:130] = -mean[..., 127:130] / std[..., 127:130]
        mask = torch.zeros_like(known, dtype=torch.bool)
        mask[:, 0] = True
        mask[:, :, 62:71] = True
        mask[:, :, 127:130] = True
        cond = condition(centers[req], active[req])
        grid = flow.time_grid(args.steps, known.device, known.dtype)
        init = torch.randn_like(known[::2]).repeat_interleave(2, 0)

        def sample(noise, partial):
            x = torch.where(mask, known, noise)
            for a, b in itertools.pairwise(grid):
                t = a.expand(len(h))
                v = flow.predict(x, t, geom.expand(len(h), -1))
                if partial:
                    v = v + adapter(x, t, cond, known, mask)
                x = torch.where(mask, known, x + (b - a) * v)
            return compose_rotation_anchor(x * std + mean, anchor[h])

        def project(x):
            if not args.clearance:
                return x
            q = x[..., :53].clamp(fk.limits[:, 0], fk.limits[:, 1])
            # Keep the measured initial condition. Correct velocity of generated frames.
            q = torch.cat([x[:, :1, :53], q[:, 1:]], 1)
            dq = torch.cat([x[:, :1, 71:124], 10 * q.diff(dim=1)], 1)
            return torch.cat([q, x[..., 53:71], dq, x[..., 124:]], -1)

        def cost(x):
            penalty = 0.0
            if args.clearance:
                fingers, arm, palm = fk(project(x), True)
                penalty = 120 * contact_cost(arm, 0.04) + 200 * contact_cost(
                    palm, 0.012
                )
                pos = fingers[:, -1].reshape(len(h), 2, 6, 3)
            else:
                pos = fk(x[:, -1]).reshape(len(h), 2, 6, 3)
            dist = (pos - centers[req][:, :, None]).norm(dim=-1).amin(2)
            error = (dist * active[req]).sum(1) / active[req].sum(1)
            maximum = (dist * active[req]).amax(1)
            q = x[..., :53]
            lo, hi = fk.limits.unbind(-1)
            excess = ((lo - q).relu() + (q - hi).relu()).square().mean((1, 2))
            acc = q.diff(n=2, dim=1).square().mean((1, 2))
            return error, maximum, excess, acc, penalty

        with torch.no_grad():
            rawbase = sample(init, False)
            masked = sample(init, True)
        noise = nn.Parameter(init.clone())
        solver = torch.optim.Adam([noise], lr=0.035)
        best = torch.full((len(h),), torch.inf, device=device)
        for it in range(args.refine + 1):
            refined = sample(noise, not args.base_guidance)
            err, mx, excess, acc, collision = cost(refined)
            objective = (
                err
                + 0.4 * mx
                + collision
                + (20 if args.clearance else 2) * excess
                + 0.2 * acc
                + 0.03 * (noise - init).square().mean((1, 2))
            )
            assert torch.isfinite(objective).all()
            with torch.no_grad():
                if not it:
                    result = refined.detach().clone()
                result[objective < best] = refined.detach()[objective < best]
                best = torch.minimum(best, objective.detach())
            if it == args.refine:
                break
            solver.zero_grad()
            objective.sum().backward()
            assert torch.isfinite(noise.grad).all()
            solver.step()
        for tag, x in [("frozen", rawbase), ("masked", masked), ("dflow", result)]:
            x = project(x)
            err, mx, excess, acc, _ = cost(x)
            assert (x[:, :, 62:65] - x[:, :1, 62:65]).abs().max() < 1e-5
            for i, j in enumerate(h):
                records.append(
                    {
                        "host": int(j),
                        "request": int(req[i]),
                        "method": tag,
                        "error_cm": float(err[i] * 100),
                        "all_in_8cm": bool(mx[i] <= 0.08),
                        "joint_excess": float(excess[i]),
                        "accel": float(acc[i]),
                    }
                )
        np.savez_compressed(
            out / f"batch_{start}.npz",
            host=h,
            donor=req,
            center=centers[req].cpu().numpy(),
            active=active[req].cpu().numpy(),
            frozen=project(rawbase).cpu().numpy(),
            masked=project(masked).cpu().numpy(),
            dflow=project(result).cpu().numpy(),
        )
        print("tested", start + len(h), flush=True)

    for start in range(0, len(hosts), 10):
        generate_batch(start)
    (out / "metrics.json").write_text(json.dumps(records, indent=2))
    for cross in [False, True]:
        for tag in ("frozen", "masked", "dflow"):
            subset = [
                r
                for r in records
                if (r["host"] != r["request"]) == cross and r["method"] == tag
            ]
            print(
                cross,
                tag,
                len(subset),
                np.median([r["error_cm"] for r in subset]),
                sum(r["all_in_8cm"] for r in subset),
            )


if __name__ == "__main__":
    main()
