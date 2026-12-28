"""Free-pose generation from pre-contact initial state and analytic surface patches."""

from build_contact_bank import (
    Adapter,
    Kinematics,
    build_model,
    OmegaConf,
    generate,
    make_rotations_relative,
    object_shape_table,
    stance_channels,
    correct_pose,
    surface_gap,
    digest,
)
from genrl.contact.flow import condition
from pathlib import Path
import argparse, torch as t, numpy as np, trimesh

p = argparse.ArgumentParser()
p.add_argument("--out", type=Path, required=True)
p.add_argument("--feedback", type=Path)
p.add_argument("--count", type=int, default=210)
p.add_argument("--device", default="cuda")
a = p.parse_args()
t.manual_seed(230)
t.set_num_threads(4)
device = a.device
root = Path(__file__).resolve().parents[2]
bank = root / "outputs/generated_motion_novel_reconstruct.npz"
z = dict(np.load(bank))
ckpt = next(Path("outputs/flow_matching-unet-geom").glob("*/checkpoints/last.pt"))
assert digest(ckpt) == str(z["checkpoint_sha256"])
w = t.load(ckpt, map_location="cpu", mmap=True, weights_only=False)
model = build_model(OmegaConf.create(w["config"]))
model.load_state_dict(w["ema"])
model = model.eval().requires_grad_(False).to(device)
adapter = Adapter().to(device)
weights = t.load("outputs/event_bank/adapter.pt", map_location="cpu", weights_only=True)
assert weights["bank_sha"] == digest(bank)
adapter.load_state_dict(weights["adapter"])
mean, std = w["mean"].to(device), w["std"].to(device)
geom = (
    object_shape_table(root / "data", np.array(["smalltable"]))[0]
    .to(device)
    .reshape(1, -1)
)
fk = Kinematics(z, device)


def tensor(x):
    return t.as_tensor(x, device=device, dtype=t.float32)


raw = tensor(z["generated_features"])
rel, anchor = make_rotations_relative(raw)
x = (rel - mean) / std
parts = trimesh.load(
    root / "data/objects/smalltable/smalltable.obj", force="mesh"
).split(only_watertight=False)
bounds = tensor(np.stack([part.bounds for part in parts]))
if a.feedback:
    data = np.load(a.feedback)
    ids = data["host"]
    assert np.isin(ids, weights["train"].numpy()).all() and len(ids) > 0
    y = (make_rotations_relative(tensor(data["clip"]))[0] - mean) / std
    q = tensor(data["weight"]).clamp(0.01, 1)
    center = tensor(data["center"])
    active = tensor(data["active"]).bool()
    tr = weights["train"].to(device)
    opt = t.optim.AdamW(adapter.parameters(), lr=1.0e-5)
    for it in range(300):
        i = t.multinomial(q, 16, replacement=True)
        j = tr[t.randint(len(tr), (16,), device=device)]
        target = t.cat([y[i], x[j]])
        cond = t.cat([condition(center[i], active[i]), x.new_zeros((16, 8))])
        mask = t.zeros_like(target, dtype=t.bool)
        mask[:, 0] = True
        mask[:, :, 62:71] = True
        mask[:, :, 127:] = True
        noise = t.randn_like(target)
        tau = t.rand(len(target), device=device).clamp(0.001, 0.999)
        v = t.where(mask, target, t.lerp(noise, target, tau[:, None, None]))
        base = model.predict(v, tau, geom.expand(len(v), -1))
        loss = (
            (base + adapter(v, tau, cond, target, mask) - target + noise).square()
            * ~mask
        ).mean()
        assert t.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        t.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
    t.save(adapter.state_dict(), a.out.with_suffix(".pt"))
adapter.eval().requires_grad_(False)
# Four near-edge pairs (under, side, top, opposite edges), two left and two right proposals.
from genrl.data.segments import _rot6d_to_matrix_torch as rotation

side = (
    (raw[:, 0, 53:56] - raw[:, 0, 62:65])[:, None] @ rotation(raw[:, 0, 65:71])
).squeeze(1)
turn = t.round(t.atan2(side[:, 1], side[:, 0]) / (np.pi / 2)) * (np.pi / 2)
u = t.stack([turn.cos(), turn.sin()], 1)
v = t.stack([u[:, 1], -u[:, 0]], 1)
rows = []
for j, (radius, width, height, mask) in enumerate(
    [
        (0.155, 0.11, -0.030, 3),
        (0.179, 0.12, -0.014, 3),
        (0.155, 0.11, 0.001, 3),
        (0.05, 0.179, -0.014, 3),
        (0.179, 0.065, -0.014, 1),
        (0.155, 0.065, -0.030, 1),
        (0.179, 0.065, -0.014, 2),
        (0.155, 0.065, -0.030, 2),
    ]
):
    c = t.zeros(len(raw), 2, 3, device=device)
    c[:, :, :2] = (
        radius * u[:, None] + width * v[:, None] * tensor([1, -1])[None, :, None]
    )
    c[:, :, 2] = height
    active = tensor([[mask & 1, mask & 2]]).bool().expand(len(raw), 2)
    c = c * active[..., None]
    rows.append((c, active))
noise = t.randn(8, *raw.shape, device=device)
results = {}
for j, (center, active) in enumerate(rows):
    for h in t.arange(a.count, device=device).split(8):
        args = (
            model,
            adapter,
            geom,
            x,
            center,
            active,
            stance_channels(fk.names, device),
            mean,
            std,
            anchor,
            fk,
            bounds,
            h,
            h,
            noise[j, h],
        )
        final = correct_pose(
            generate(*args, pin_stance=False, steps=12, refine=25)[2],
            center[h],
            active[h],
            fk,
            bounds,
        )
        finger, arm, palm = fk(final, True)
        pts = finger.reshape(len(h), 10, 2, 6, 3)
        gap = (pts[:, -1] - center[h, :, None]).norm(dim=-1).amin(-1)
        mid = bounds.mean(1)
        half = (bounds[:, 1] - bounds[:, 0]) / 2
        depth = (-surface_gap(t.cat([arm, palm], -2), mid, half)).relu().amax(1)
        idle = surface_gap(pts[:, -1], mid, half)
        ok = (
            ((gap <= 0.08) | ~active[h]).all(1)
            & (depth <= 0.003)
            & ((idle >= 0.015) | active[h]).all(1)
        )
        for key, val in dict(
            host=h,
            clip=final,
            center=center[h],
            active=active[h],
            points=pts[:, -1],
            path=pts.mean(3),
            arm=arm[:, -1].reshape(len(h), 2, 12, 3)[:, :, [0, 11]],
            valid=ok,
            depth=depth,
            gap=gap,
        ).items():
            assert t.isfinite(val).all()
            results.setdefault(key, []).append(val.detach().cpu().numpy())
    print("proposal", j, flush=True)
np.savez_compressed(a.out, **{k: np.concatenate(v) for k, v in results.items()})
