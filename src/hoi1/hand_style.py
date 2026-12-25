"""Reference-distribution hand reward without time- or clip-specific targets."""

import numpy as np
import torch

from active_adaptation.envs.mdp.rewards.base import RewardV2
from .commands.data import _resolve_motion_path


class hand_style(RewardV2):
    def __init__(self, weight: float, path: str = "outputs/hand_style.npz"):
        super().__init__(weight, track_var=False)
        self.path = _resolve_motion_path(path)

    def _initialize(self, env):
        super()._initialize(env)
        robot = self.command_manager.robot
        with np.load(self.path, allow_pickle=False) as d:
            ids = [
                [robot.joint_names.index(name) for name in hand] for hand in d["names"]
            ]
            self.ids = torch.tensor(ids, device=self.device)
            signs = torch.as_tensor(d["sign"], device=self.device)
            self.scale = signs.repeat(1, 2) / torch.as_tensor(
                d["scale"], device=self.device
            )
            self.centers = torch.as_tensor(d["centers"], device=self.device)
            self.norm = self.centers.square().sum(1)
        print(f"Hand style codebook {self.path} shape={self.centers.shape}", flush=True)

    def _compute(self):
        robot = self.command_manager.robot
        q = robot.data.joint_pos[:, self.ids]
        v = robot.data.joint_vel[:, self.ids]
        x = (torch.cat((q, v), -1) * self.scale).reshape(-1, 18)
        dist = x.square().sum(1) + (self.norm - 2 * (x @ self.centers.T)).amin(1)
        # Small in-distribution deviations are free. No positive survival reward.
        penalty = (dist / 9.0 - 0.15).clamp_min(0)
        return -(penalty / (1 + penalty)).view(-1, 2).mean(-1, keepdim=True)


class interaction_smp(RewardV2):
    """Whole-body denoising residual, conditional on requested hands and event phase."""

    def __init__(self, weight: float, path: str = "outputs/fidelity/body.pt"):
        super().__init__(weight, track_var=False)
        self.path = _resolve_motion_path(path)

    def _initialize(self, env):
        super()._initialize(env)
        from torch import nn

        z = torch.load(self.path, map_location=self.device, weights_only=True)
        robot = self.command_manager.robot
        self.ids = [robot.joint_names.index(n) for n in z["names"]]
        self.body = [
            robot.body_names.index(n)
            for n in ["pelvis", "left_ankle_roll_link", "right_ankle_roll_link"]
        ]
        self.mu, self.sd, self.weight_group = (z[k] for k in ("mu", "sd", "weights"))
        w = 5 * len(self.mu)
        self.net = nn.Sequential(
            nn.Linear(w + 5, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, w),
        ).to(self.device)
        self.net.load_state_dict(z["state"])
        self.net.requires_grad_(False).eval()
        self.history = torch.zeros(21, self.num_envs, len(self.mu), device=self.device)
        self.ptr = 0

    def reset(self, env_ids, tensordict):
        self.history[:, env_ids] = 0

    @torch.no_grad()
    def _compute(self):
        c = self.command_manager
        q = c.robot_joint_pos[:, self.ids]
        p = c.robot_body_pos_w[:, self.body]
        delta = p[:, 0] - c.obj_pos_w
        feat = torch.cat(
            [
                q,
                delta[:, :2].norm(dim=1, keepdim=True),
                delta[:, 2:],
                p[:, 1:, 2] - p[:, :1, 2],
            ],
            1,
        )
        self.history[self.ptr] = ((feat - self.mu) / self.sd).clamp(-6, 6)
        x = torch.cat(
            [self.history[(self.ptr - i) % 21] for i in (20, 15, 10, 5, 0)], 1
        )
        self.ptr = (self.ptr + 1) % 21
        r = c.hand_request
        on = r.active[r.choice] & ~r.disabled
        t = r.phase()
        eps = torch.randn_like(x)
        pred = self.net(
            torch.cat(
                [
                    0.8 * x + 0.6 * eps,
                    on.float(),
                    (t < -10).float()[:, None],
                    (t > 20).float()[:, None],
                    x.new_full((len(x), 1), 0.6),
                ],
                1,
            )
        )
        e = (
            (pred - eps).square().reshape(len(x), 5, -1).mean(1) * self.weight_group
        ).sum(1)
        return (-e.clamp_max(3) * (c.time_steps >= 20))[:, None]
