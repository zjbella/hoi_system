"""Conditional flow over a train-family motion basis. Distances in meters, times in 50 Hz ticks."""

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import yaml
from scipy.spatial.transform import Rotation
from genrl.contact.geometry import Kinematics
from genrl.data.segments import _rot6d_to_matrix_torch as rot


def R(q):
    return (
        Rotation.from_quat(q.reshape(-1, 4)[:, [1, 2, 3, 0]])
        .as_matrix()
        .reshape(*q.shape[:-1], 3, 3)
    )


def six(m):
    return m[..., :2].swapaxes(-2, -1).reshape(*m.shape[:-2], 6)


def cat(*a):
    return np.concatenate(a, -1).astype("f")


def load(legacy_reset=False):
    z = dict(np.load("data/smalltable_42clip_var5.npz", allow_pickle=True))
    p = dict(np.load("outputs/reference_pairs.npz"))
    b = dict(np.load("outputs/generated_motion_novel_reconstruct.npz"))
    meta = yaml.safe_load(open("data/meta.yaml"))
    assert (
        meta["joint_names"] == b["joint_names"].tolist()
        and meta["body_names"][0] == "pelvis"
    )
    assert np.array_equal(b["motion_names"], z["motion_names"])
    lengths = z["motion_lengths"].astype(int)
    start = lengths.cumsum() - lengths
    t = p["event"]
    # Full start state for inference, separate 0.9s approach / 0.3s effect training clip.
    i = start[:, None] + t[:, None] + np.arange(-45, 16, 5)
    assert (t + 15 < lengths).all()
    o = z["object_pos_w"]
    Q = R(z["object_quat_w"][start])

    def feat(idx):
        q = Q if idx.ndim == 1 else Q[:, None]
        origin = o[start] if idx.ndim == 1 else o[start, None]

        def local(v):
            return np.einsum("...i,...ij->...j", v, q)

        return cat(
            z["joint_pos"][idx],
            local(z["body_pos_w"][idx, 0] - origin),
            six(q.swapaxes(-1, -2) @ R(z["body_quat_w"][idx, 0])),
            local(o[idx] - origin),
            six(q.swapaxes(-1, -2) @ R(z["object_quat_w"][idx])),
        )

    # Derive the same benchmark goal as Isaac, never read achieved poses or outcomes.
    ids = [meta["body_names"].index(v) for v in b["contact_body_names"]]
    contact = (z["contact_label"][:, ids] > 0).any(-1)
    goals = []
    for s, l, e in zip(start, lengths, t):
        j = np.arange(s + e + 20, s + l)
        valid = j[contact[j] & (np.linalg.norm(o[j] - o[s], axis=-1) > 0.20)]
        goals.append(valid[len(valid) // 2])
    goals = np.array(goals)
    base = cat(
        feat(start),
        z["joint_vel"][start],
        z["body_lin_vel_w"][start, 0] if legacy_reset else np.zeros_like(o[start]),
        z["body_ang_vel_w"][start, 0] if legacy_reset else np.zeros_like(o[start]),
        o[start],
        six(Q),
        z["object_lin_vel_w"][start],
        z["object_ang_vel_w"][start],
    )

    def context(g):
        return cat(
            base,
            np.einsum("bi,bij->bj", o[g] - o[start], Q),
            six(Q.transpose(0, 2, 1) @ R(z["object_quat_w"][g])),
        )

    families = np.array([s.rsplit("_v", 1)[0] for s in b["motion_names"]])
    split = np.where(p["held"], 2, np.where(np.arange(len(t)) // 5 % 5 == 1, 1, 0))
    assert all(len(set(split[families == f])) == 1 for f in set(families))
    # Keep several feasible terminal goal labels for the same training interaction.
    ctx = np.stack(
        [
            context(g)
            for g in (
                goals,
                (goals + start + t + 20) // 2,
                (goals + start + lengths - 1) // 2,
            )
        ]
    )
    return p, b, feat(i), ctx, split, goals - start, o[goals], z["object_quat_w"][goals]


class Flow(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d + k + 1, 192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Linear(192, k),
        )

    def forward(self, x, t, c):
        return self.net(torch.cat([x, t, c], 1))

    @torch.no_grad()
    def sample(self, context, noise, steps=24):
        x = noise
        for i in range(steps):
            x = x + self(x, x.new_full((len(x), 1), i / steps), context) / steps
        return x


def train_or_load(args, train, x, ctx):
    def norm(a):
        return a.mean(0), a.std(0).clamp_min(0.05)

    mu, sd = norm(ctx[:, train].flatten(0, 1))
    # Latent dimensions are scaled to unit variance, with truncated high frequencies.
    m, s = norm(x[train])
    y = ((x[train] - m) / s).flatten(1)
    _, sv, v = torch.linalg.svd(y, full_matrices=False)
    basis = v[:24]
    scale = sv[:24] / (len(y) - 1) ** 0.5
    code = (y @ basis.T) / scale
    cond = ((ctx - mu) / sd).clamp(-4, 4)
    model = Flow(len(mu), len(scale)).to(x.device)
    if args.parent:
        ck = torch.load(
            args.parent / "flow.pt", map_location=x.device, weights_only=True
        )
        for key, a in zip(
            ("mu", "sd", "m", "s", "basis", "scale"), (mu, sd, m, s, basis, scale)
        ):
            torch.testing.assert_close(a, ck[key])
        model.load_state_dict(ck["state"])
        file = (
            "feedback.npz"
            if args.feedback_actor == "wrist"
            else args.feedback_actor + "_feedback.npz"
        )
        with np.load(args.parent / file) as z:
            assert (z["split"] == 0).all() and len(z["host"]) > 0
            pos = torch.as_tensor(z["code"], device=x.device)
            inp = torch.as_tensor(z["context"], device=x.device)
            weight = torch.as_tensor(z["weight"], device=x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00008 if args.parent else 0.001)
    train_c = cond[:, train]
    for it in range(args.steps):
        j = torch.randint(len(code), (128,), device=x.device)
        target = code[j]
        c = train_c[torch.randint(3, (128,), device=x.device), j]
        if args.parent:
            k = torch.multinomial(weight, 64, replacement=True)
            target[:64] = pos[k]
            c[:64] = inp[k]
        t = torch.rand(128, 1, device=x.device)
        eps = torch.randn_like(target)
        v = model(torch.lerp(eps, target, t), t, c + torch.randn_like(c) * 0.025)
        loss = (v - (target - eps)).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if it % 250 == 0:
            print(it, float(loss.detach()))
    torch.save(
        dict(
            mu=mu, sd=sd, m=m, s=s, basis=basis, scale=scale, state=model.state_dict()
        ),
        args.out / "flow.pt",
    )
    return model, cond[0], m, s, basis, scale


def surface(points, bounds):
    lo, hi = bounds[:, 0], bounds[:, 1]
    x = points.unsqueeze(-2)
    closest = x.clamp(lo, hi)
    # Project points inside a box to its nearest face as well.
    dist = torch.cat([x - lo, hi - x], -1)
    gap, k = dist.min(-1)
    norm = (
        torch.eye(3, device=x.device)[k % 3] * torch.where(k < 3, -1.0, 1.0)[..., None]
    )
    closest = closest + norm * gap.relu()[..., None]
    delta = x - closest
    d = delta.norm(dim=-1)
    best = d.argmin(-1)

    def pick(t):
        return t.gather(-2, best[..., None, None].expand(*best.shape, 1, 3)).squeeze(-2)

    return pick(closest), pick(norm), d.amin(-1), gap.relu().amax(-1)


def decode(fk, clip, bounds):
    # Kinematics uses 71 pose channels. No finite-difference velocities required.
    f, a, palm = fk(clip, True)
    f = f.reshape(len(f), 13, 2, 6, 3)
    a = a.reshape(len(f), 13, 2, 12, 3)
    point, normal, gap, depth = surface(f, bounds)
    weights = torch.softmax(-gap / 0.012, -1)
    center = (point * weights[..., None]).sum(-2)
    hand = f.mean(-2)
    # Three sparse hand frames; direction is an anatomically defined wrist-to-fingers axis.
    axis = nn.functional.normalize(hand - a[:, :, :, 0], dim=-1)
    detail = torch.cat(
        [
            a[:, :, :, 0],
            axis,
            f.flatten(-2),
            torch.exp(-gap / 0.025),
            (weights[..., None] * normal).sum(-2),
        ],
        -1,
    )
    detail = detail[:, [5, 7, 9]].transpose(1, 2).flatten(2)
    miss = gap[:, 9].amin(-1).amax(-1)
    penetration = depth[:, :10].flatten(1).amax(-1)
    quality = -(miss / 0.06 + penetration / 0.03)
    return dict(
        center=center[:, 9],
        path=hand[:, :10],
        active=torch.ones_like(miss[:, None], dtype=torch.bool).expand(-1, 2),
        arm=a[:, 9].index_select(2, torch.tensor([0, 11], device=f.device)),
        detail=detail,
        quality=quality,
        miss=miss,
        penetration=penetration,
        effect=clip[:, 12, 62:65] - clip[:, 9, 62:65],
    )


def main(args):
    import trimesh

    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(37)
    p, b, clips, C, split, frame, goal, quat = load(args.legacy_reset)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def T(x):
        return torch.as_tensor(x, device=dev)

    train = T((split == 0) & p["active"].all(1))
    model, cc, m, s, basis, scale = train_or_load(args, train, T(clips), T(C))
    fk = Kinematics(b, dev)
    bounds = T(
        np.array(
            [
                a.bounds
                for a in trimesh.load(
                    "data/objects/smalltable/smalltable.obj", force="mesh"
                ).split(only_watertight=False)
            ],
            dtype="f",
        )
    )
    h = np.flatnonzero(p["active"].all(1) & p["active"][p["donors"][:, 0]].all(1))
    donor = p["donors"][h, 0]
    turn = p["turn"][h, 0]
    # A and B are controls only. Never look at either when sampling generated lanes.
    host = np.repeat(h, args.k + 2)
    lane = np.tile(np.arange(args.k + 2), len(h))
    context = cc[T(host)]
    torch.manual_seed(args.seed)
    code = model.sample(context, torch.randn(len(host), len(scale), device=dev))
    x = m + s * ((code * scale) @ basis).reshape(-1, *m.shape)
    predicted = None
    if args.support:
        from support import build, anchor

        support = build(
            T(C[0]), T(clips), T(p["event"]), train, T(p["rot"].astype("f"))
        )
        torch.save(support, args.out / "support.pt")
        x, predicted = anchor(
            x,
            T(C[0, host]),
            support,
            (T(lane) - 2).clamp_min(0),
            0.0 if args.anchor_only else 0.4,
        )
    x[:, :10, 62:71] = x.new_tensor([0, 0, 0, 1, 0, 0, 0, 1, 0])
    for sl in (slice(56, 62), slice(65, 71)):
        x[..., sl] = rot(x[..., sl])[..., :2].transpose(-1, -2).flatten(-2)
    x[:, :, :53] = x[:, :, :53].clamp(fk.limits[:, 0], fk.limits[:, 1])
    x[T(lane == 0)] = T(clips[h])
    x[T(lane == 1)] = T(clips[donor])
    out = decode(fk, x, bounds)

    # Preserve exact legacy center/arm commands in A/B. Rotate all donor coordinates together.
    def spin(t):
        return (t.reshape(len(h), -1, 3) @ T(p["rot"][turn].astype("f"))).reshape_as(t)

    for k in ["arm", "path", "effect"]:
        out[k][T(lane == 1)] = spin(out[k][T(lane == 1)])
    u = out["detail"][T(lane == 1)].view(len(h), 2, 3, 33)
    u[..., :24] = spin(u[..., :24])
    u[..., -3:] = spin(u[..., -3:])
    out["detail"][T(lane == 1)] = u.flatten(2)
    out["center"][T(lane == 0)] = T(p["center"][0, h].astype("f"))
    out["center"][T(lane == 1)] = T(p["center"][turn, donor].astype("f"))
    out.update(context=context, code=code, clip=x)
    data = {k: v.detach().cpu().numpy().copy() for k, v in out.items()}
    assert all(np.isfinite(v).all() for v in data.values())
    data.update(
        host=host,
        lane=lane,
        split=split[host],
        frame=frame[host],
        goal=goal[host],
        quat=quat[host],
        task=C[0, host],
        donor=np.where(lane == 1, np.repeat(donor, args.k + 2), -1),
        turn=np.where(lane == 1, np.repeat(turn, args.k + 2), 0),
    )
    if args.independent:
        # A and B use the same train-only timing estimate as generated candidates.
        assert predicted is not None
        fixed = predicted.cpu().numpy().reshape(len(h), -1)[:, 0]
        data["clock"] = np.repeat(fixed, args.k + 2)
    np.savez(args.out / "pool.npz", **data)
    print(
        "tasks",
        len(h),
        "train/val/test",
        np.bincount(split[h]),
        "median gap",
        np.median(data["miss"][lane >= 2]),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--legacy-reset", action="store_true")
    ap.add_argument("--anchor-only", action="store_true")
    ap.add_argument("--support", action="store_true")
    ap.add_argument("--independent", action="store_true")
    ap.add_argument("--feedback-actor", default="wrist")
    ap.add_argument("--parent", type=Path)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=81)
    ap.add_argument("--k", type=int, default=8)
    main(ap.parse_args())
