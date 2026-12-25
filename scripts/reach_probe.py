"""Small, teacher-only differential IK experiment in Isaac. No player inputs change.

Match three reference targets in the current object frame on the designated hand:
wrist, thumb and remaining digits. Correct just the seven arm motors. These
privileged actions may influence the table and are excluded from policy metrics.
"""

import torch


def groups(x):
    """Reduce [..,7,D] landmarks or Jacobians to wrist, thumb and other fingers."""
    return torch.cat(
        (
            x[..., :1, :],
            x[..., 1:3, :].mean(-2, keepdim=True),
            x[..., 3:7, :].mean(-2, keepdim=True),
        ),
        dim=-2,
    )


def correct(jac, error, damping=0.06):
    # Each of the three landmarks gets equal weight. Cap Cartesian deviation
    # before applying the damped pseudoinverse; the motor adjustment is limited.
    e = error * (0.10 / error.norm(dim=-1, keepdim=True).clamp_min(0.10))
    J = jac.flatten(1, 2)
    eye = torch.eye(J.size(-1), device=jac.device, dtype=jac.dtype)
    lhs = J.mT @ J + damping**2 * eye
    rhs = J.mT @ e.flatten(1).unsqueeze(-1)
    delta, info = torch.linalg.solve_ex(lhs, rhs)
    return torch.where(info[:, None] == 0, delta.squeeze(-1), 0.0).clamp(-0.15, 0.15)


class WristServo:
    def __init__(self, c, arms, active):
        from hoi1.grip_teacher import NAMES
        from hoi1_learning._digit_target import ARMS

        self.c = c
        self.arm = arms
        assert not c.robot.is_fixed_base
        self.select = active.long().argmax(-1)
        device = self.select.device
        self.rows = torch.arange(len(active), device=device)
        self.columns = torch.tensor(
            [c.robot.joint_names.index(k) + 6 for k in ARMS], device=device
        ).view(2, 7)[self.select]
        names = [
            u
            for i, side in enumerate(("left", "right"))
            for u in [side + "_wrist_yaw_link", *NAMES[i * 6 : (i + 1) * 6]]
        ]
        self.body = torch.tensor(
            [c.robot.body_names.index(k) for k in names], device=device
        ).view(2, 7)[self.select]
        self.reference = torch.tensor(
            [c.motion_body_names.index(k) for k in names], device=device
        ).view(2, 7)[self.select]
        self.action = torch.tensor(arms.action, device=device).view(2, 7)[self.select]
        self.scales = arms.scale.view(2, 7)[self.select]

    def __call__(self, a, gain):
        from active_adaptation.utils.math import quat_rotate, quat_rotate_inverse

        c = self.c
        r = self.rows
        f = c._future_frame_idx[:, 0]
        X = c.motion._body_pos_w[f[:, None], self.reference]
        delta = groups(X) - c.motion.object_pos_w[f, None]
        local = quat_rotate_inverse(
            c.motion.object_quat_w[f, None].expand(-1, 3, -1), delta
        )
        goal = (
            quat_rotate(c.obj_quat_w[:, None].expand(-1, 3, -1), local)
            + c.obj_pos_w[:, None]
        )
        current = groups(c.robot_body_pos_w[r[:, None], self.body])
        J = c.robot.root_physx_view.get_jacobians()
        idx = self.columns[:, None, None].expand(-1, 7, 3, -1)
        js = J[r[:, None], self.body, :, :].narrow(2, 0, 3).gather(-1, idx)
        jac = groups(js.flatten(2)).unflatten(-1, (3, 7))
        update = correct(jac, goal - current)
        a[r[:, None], self.action] += update * gain[:, None] / self.scales
