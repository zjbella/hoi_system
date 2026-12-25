"""No Isaac runtime or CUDA needed. Run after the first physical round."""

from pathlib import Path
import sys

sys.path.insert(0, "scripts")
import torch
import numpy as np
from deploy import select, task
from propose import load, surface
from select_mode import feedback, features

torch.set_num_threads(2)


def read(d):
    return torch.load(d, map_location="cpu", weights_only=True)


def verify(d):
    p = dict(np.load(d / "pool.npz"))
    y = dict(np.load(d / "wrist.npz"))
    assert all(np.isfinite(v).all() for v in p.values())
    valid = feedback(p, y)
    assert (valid["split"] == 0).all() and (valid["lane"] >= 2).all()
    assert (
        np.all(y["stable"] <= y["joint"])
        and np.all(y["joint"] <= y["contact"])
        and np.all(y["joint"] <= y["goal"])
    )
    assert not (y["stable"] & y["fall"]).any()
    assert all(
        len(set(p["split"][p["host"] // 5 == f])) == 1
        for f in np.unique(p["host"] // 5)
    )
    # A/B are not candidates. Host, terminal timestep and donor identifiers are not inputs to ranking.
    before = features(p)
    altered = dict(p)
    for name in ("host", "frame", "split", "lane", "turn", "donor"):
        altered[name] = np.zeros_like(p[name])
    torch.testing.assert_close(features(altered), before)
    print("checked split, rank inputs, event order and replay:", d)
    return p


d = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/r0")
p = verify(d)
if (d / "support.pt").exists():
    support = read(d / "support.pt")
    assert len(support["keys"]) == 4 * int(
        (load()[0]["active"].all(1) & (load()[4] == 0)).sum()
    )
else:
    support = None
host = np.unique(p["host"])[::20]
ix = np.array([np.flatnonzero(p["host"] == h)[0] for h in host])
z = np.load("data/smalltable_42clip_var5.npz")
i = np.r_[0, np.cumsum(z["motion_lengths"])[:-1]][host]
state = {
    k: z[k][i]
    for k in (
        "joint_pos",
        "joint_vel",
        "object_pos_w",
        "object_quat_w",
        "object_lin_vel_w",
        "object_ang_vel_w",
    )
}
state.update(
    root_pos_w=z["body_pos_w"][i, 0],
    root_quat_w=z["body_quat_w"][i, 0],
    root_lin_vel_w=np.zeros((len(i), 3)),
    root_ang_vel_w=np.zeros((len(i), 3)),
    goal_pos_w=p["goal"][ix],
    goal_quat_w=p["quat"][ix],
)
ctx = task(state)
np.testing.assert_allclose(ctx[:, :124], p["task"][ix, :124], atol=1e-5)
np.testing.assert_allclose(ctx[:, 130:], p["task"][ix, 130:], atol=1e-5)
if support is not None:
    np.testing.assert_allclose(ctx, p["task"][ix], atol=1e-5)
np.savez(d / "example_state.npz", **state)
names = np.load("configs/links.npz")


def run():
    return select(
        ctx,
        read(d / "flow.pt"),
        read(d / "wrist_score.pt"),
        names,
        8,
        512,
        support=support,
    )


a = run()
b = run()
for key in a:
    np.testing.assert_allclose(a[key], b[key], atol=1e-5)
assert (a["scores"].argmax(1) == a["lane"]).all()
assert a["clip"].shape == (len(i), 13, 71)
np.testing.assert_allclose(a["clip"][:, :10, 62:65], 0, atol=1e-6)
assert a["active"].all() and np.isfinite(a["clip"]).all()
ctx[:, -9:-6] *= -1
new = run()
assert not np.allclose(new["clip"], a["clip"])
# Target changes must affect the generated plan before any simulation.
print(
    "fixed-noise goal intervention, mean center shift (m)",
    np.linalg.norm(a["center"] - new["center"], axis=-1).mean(),
)
point, n, gap, depth = surface(
    torch.tensor([[1.2, 0.0, 0.0], [0.0, 0.0, -0.8]]),
    torch.tensor([[[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]]),
)
torch.testing.assert_close(point, torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]))
torch.testing.assert_close(depth, torch.tensor([0.0, 0.2]))
print("deployment/repeatability/surface checks passed")
