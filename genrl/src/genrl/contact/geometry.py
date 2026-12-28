"""Object-frame FK, table clearance and bounded upper-body refinement."""

from pathlib import Path

import mujoco as mj
import torch
from scipy.spatial.transform import Rotation

from genrl.data.segments import _rot6d_to_matrix_torch as rotation

GEN = Path(__file__).resolve().parents[3]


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


def correct_pose(x, center, active, fk, bounds, iterations=80):
    """Keep the measured first frame, pelvis and leg stance. Retain predicted velocity channels."""
    mid = bounds.mean(1)
    half = (bounds[:, 1] - bounds[:, 0]) / 2

    def obstruction(points, radius):
        delta = (points[..., None, :] - mid).abs() - half
        sdf = delta.clamp_min(0).norm(dim=-1) + delta.amax(-1).clamp_max(0.0)
        cost = (radius - sdf).relu().square().amax(-1)
        return cost.mean((1, 2)) + 0.2 * cost.amax((1, 2))

    mask = torch.tensor(
        [not any(p in n for p in ("hip", "knee", "ankle")) for n in fk.names],
        device=x.device,
    )
    delta = torch.nn.Parameter(torch.zeros_like(x[:, 1:, :53]))
    solver = torch.optim.Adam([delta], lr=0.012)
    best = torch.full((len(x),), torch.inf, device=x.device)
    result = x.clone()
    for i in range(iterations):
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
        solver.zero_grad()
        energy.sum().backward()
        solver.step()

    return result
