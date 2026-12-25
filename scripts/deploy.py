"""Independent candidate generation and top-1 selection. Does not import Isaac or load motion files."""

from pathlib import Path
import argparse
import numpy as np
import torch
import trimesh
from propose import Flow, Kinematics, decode, cat, R, six
from select_mode import predict
from genrl.data.segments import _rot6d_to_matrix_torch as rot


def task(z):
    """Batched environment-local wxyz poses, simulator joint order, goal in world coordinates."""
    Q = R(z["object_quat_w"])

    def local(v):
        return np.einsum("bi,bij->bj", v, Q)

    def relative(q):
        return six(Q.transpose(0, 2, 1) @ R(q))

    return cat(
        z["joint_pos"],
        local(z["root_pos_w"] - z["object_pos_w"]),
        relative(z["root_quat_w"]),
        local(z["object_pos_w"] * 0),
        relative(z["object_quat_w"]),
        z["joint_vel"],
        z["root_lin_vel_w"],
        z["root_ang_vel_w"],
        z["object_pos_w"],
        six(Q),
        z["object_lin_vel_w"],
        z["object_ang_vel_w"],
        local(z["goal_pos_w"] - z["object_pos_w"]),
        relative(z["goal_quat_w"]),
    )


def infrastructure(names, device):
    mesh = trimesh.load("data/objects/smalltable/smalltable.obj", force="mesh")
    bounds = torch.as_tensor(
        np.array([a.bounds for a in mesh.split(only_watertight=False)]),
        device=device,
        dtype=torch.float32,
    )
    return Kinematics(names, device), bounds


def prepare(x, fk):
    # Object is stationary up to the first touch by construction.
    x[:, :10, 62:71] = x.new_tensor([0, 0, 0, 1, 0, 0, 0, 1, 0])
    x[:, :, :53] = x[:, :, :53].clamp(fk.limits[:, 0], fk.limits[:, 1])
    for sl in (slice(56, 62), slice(65, 71)):
        x[..., sl] = rot(x[..., sl])[..., :2].transpose(-1, -2).flatten(-2)
    return x


@torch.no_grad()
def propose(ctx, ck, names, k=8, seed=81, device="cpu", support=None):
    fk, bounds = infrastructure(names, device)
    t = torch.as_tensor(ctx, device=device, dtype=torch.float32)
    c = ((t - ck["mu"]) / ck["sd"]).clamp(-4, 4).repeat_interleave(k, 0)
    net = Flow(c.size(-1), len(ck["scale"])).to(device)
    net.load_state_dict(ck["state"])
    eps = torch.randn(
        len(c),
        len(ck["scale"]),
        generator=torch.Generator(device=device).manual_seed(seed),
        device=device,
    )
    z = net.sample(c, eps)
    x = ck["m"] + ck["s"] * ((z * ck["scale"]) @ ck["basis"]).reshape(
        -1, *ck["m"].shape
    )
    clock = None
    if support is not None:
        from support import anchor

        x, clock = anchor(
            x,
            t.repeat_interleave(k, 0),
            support,
            torch.arange(k, device=device).repeat(len(t)),
        )
    x = prepare(x, fk)
    out = decode(fk, x, bounds)
    if clock is not None:
        out["clock"] = clock.reshape(-1, k)[:, 0].repeat_interleave(k)
    out.update(context=c, code=z, clip=x, task=t.repeat_interleave(k, 0))
    return {key: v.cpu().numpy() for key, v in out.items()}


def select(ctx, flow, scorer, names, k, seed, device="cpu", support=None):
    p = propose(ctx, flow, names, k, seed, device, support)
    scores = predict(p, scorer).reshape(-1, k)
    j = np.arange(len(ctx)) * k + scores.argmax(1)
    return dict(
        clock=p["clock"][j] if support is not None else np.full(len(ctx), -1),
        **{
            key: p[key][j]
            for key in (
                "center",
                "active",
                "arm",
                "path",
                "detail",
                "effect",
                "clip",
                "task",
                "miss",
            )
        },
        scores=scores,
        lane=j % k,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("state", type=Path)
    ap.add_argument("flow", type=Path)
    ap.add_argument("score", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--support", type=Path)
    ap.add_argument("--names", type=Path, default=Path("configs/links.npz"))
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=81)
    a = ap.parse_args()
    load = lambda path: torch.load(path, weights_only=True, map_location="cpu")
    r = select(
        task(np.load(a.state)),
        load(a.flow),
        load(a.score),
        np.load(a.names),
        a.k,
        a.seed,
        support=load(a.support) if a.support else None,
    )
    np.savez(a.output, **r)
    print("picked lanes", r["lane"], "max estimated finger gap", float(r["miss"].max()))
