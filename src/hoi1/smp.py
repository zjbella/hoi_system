"""SMP checkpoint inference primitives used by HOI rewards.

The implementation deliberately mirrors ``../smp`` but has no mjlab dependency,
so Isaac training environments can load the supplied G1 motion-prior checkpoint.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from active_adaptation.utils.math import (
    matrix_from_quat,
    quat_conjugate,
    quat_mul,
    quat_rotate_inverse,
    yaw_quat,
)


SMP_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
SMP_EE_BODY_NAMES = (
    "left_ankle_roll_link", "right_ankle_roll_link", "torso_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link",
)
SMP_FEATURE_DIM = 59
LOWER_BODY_JOINT_NAMES = SMP_JOINT_NAMES[:15]
LOWER_BODY_EE_BODY_NAMES = SMP_EE_BODY_NAMES[:2]
FEATURE_PROFILES = {
    "full_body": (SMP_JOINT_NAMES, SMP_EE_BODY_NAMES),
    "lower_body": (LOWER_BODY_JOINT_NAMES, LOWER_BODY_EE_BODY_NAMES),
}


class _Timesteps(nn.Module):
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        exponent = -math.log(10000.0) * torch.arange(128, dtype=torch.float32, device=t.device) / 128
        return torch.cat([torch.cos(t.float()[:, None] * torch.exp(exponent)[None]), torch.sin(t.float()[:, None] * torch.exp(exponent)[None])], dim=-1)


class _TimestepEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(256, dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(x)))


class _AdaLayerNormSingle(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.time_proj = _Timesteps()
        self.timestep_embedder = _TimestepEmbedding(dim)
        self.silu = nn.SiLU()
        self.linear = nn.Linear(dim, 6 * dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.linear(self.silu(self.timestep_embedder(self.time_proj(t)))).unsqueeze(1)


class _SwiGLU(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, 8 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.proj(x).chunk(2, dim=-1)
        return F.silu(a) * b


class _FeedForward(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.act = _SwiGLU(dim)
        self.dropout = nn.Dropout(dropout)
        self.proj_out = nn.Linear(4 * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_out(self.dropout(self.act(x)))


class _Block(nn.Module):
    def __init__(self, dim: int, nhead: int, dropout: float):
        super().__init__()
        self.nhead, self.head_dim = nhead, dim // nhead
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.to_q, self.to_k, self.to_v = (nn.Linear(dim, dim, bias=False) for _ in range(3))
        self.to_out = nn.Linear(dim, dim, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ff = _FeedForward(dim, dropout)
        self.scale_shift_table = nn.Parameter(torch.randn(1, 1, 6, dim) / dim**0.5)

    def _attention(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        shape = (b, n, self.nhead, self.head_dim)
        q = self.to_q(x).reshape(shape).transpose(1, 2)
        k = self.to_k(x).reshape(shape).transpose(1, 2)
        v = self.to_v(x).reshape(shape).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self.attn_dropout(self.to_out(out.transpose(1, 2).reshape(b, n, -1)))

    def forward(self, x: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = (self.scale_shift_table + time.reshape(x.shape[0], 1, 6, -1)).chunk(6, dim=-2)
        h = self.norm1(x) * (1 + scale_a.squeeze(-2)) + shift_a.squeeze(-2)
        x = x + gate_a.squeeze(-2) * self._attention(h)
        h = self.norm2(x) * (1 + scale_m.squeeze(-2)) + shift_m.squeeze(-2)
        return x + gate_m.squeeze(-2) * self.ff(h)


class DiffusionDenoiser(nn.Module):
    """Architecture serialized by the supplied SMP G1 checkpoints."""

    def __init__(self, feature_dim: int, window_size: int, d_model: int = 256, nhead: int = 8, num_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        if d_model % nhead:
            raise ValueError(f"d_model={d_model} must be divisible by nhead={nhead}")
        self.preprocess_conv = nn.Conv1d(feature_dim, feature_dim, 1, bias=False)
        self.proj_in = nn.Linear(feature_dim, d_model, bias=False)
        self.adaln_single = _AdaLayerNormSingle(d_model)
        pe = torch.zeros(1, max(window_size, 32), d_model)
        position = torch.arange(pe.shape[1]).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[0, :, 0::2], pe[0, :, 1::2] = torch.sin(position * div), torch.cos(position * div)
        self.sequence_pos_encoder = nn.Module()
        self.sequence_pos_encoder.register_buffer("pe", pe, persistent=False)
        self.blocks = nn.ModuleList([_Block(d_model, nhead, dropout) for _ in range(num_layers)])
        self.proj_out = nn.Linear(d_model, feature_dim, bias=False)
        self.postprocess_conv = nn.Conv1d(feature_dim, feature_dim, 1, bias=False)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.preprocess_conv(x_t.transpose(1, 2)).transpose(1, 2) + x_t
        h = self.proj_in(h) + self.sequence_pos_encoder.pe[:, : h.shape[1]]
        time = self.adaln_single(t)
        for block in self.blocks:
            h = block(h, time)
        h = self.proj_out(h)
        return self.postprocess_conv(h.transpose(1, 2)).transpose(1, 2) + h


class DDPMScheduler(nn.Module):
    def __init__(self, num_timesteps: int):
        super().__init__()
        def alpha_bar(t: float) -> float:
            return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
        betas = torch.tensor([min(1.0 - alpha_bar((i + 1) / num_timesteps) / alpha_bar(i / num_timesteps), 0.999) for i in range(num_timesteps)])
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        self.num_timesteps = num_timesteps
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

    def add_noise(self, x_0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        shape = (-1, *([1] * (x_0.ndim - 1)))
        return self.sqrt_alphas_cumprod[t].view(shape) * x_0 + self.sqrt_one_minus_alphas_cumprod[t].view(shape) * noise


def load_prior(
    path: str, device: torch.device
) -> tuple[DiffusionDenoiser, DDPMScheduler, torch.Tensor, torch.Tensor, int, str]:
    ckpt: dict[str, Any] = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    profile = str(cfg.get("feature_profile", "full_body"))
    if profile not in FEATURE_PROFILES:
        raise ValueError(f"Unknown SMP feature profile {profile!r} in {path}.")
    joints, ee_bodies = FEATURE_PROFILES[profile]
    expected_feature_dim = 3 + 6 + len(joints) + 3 * len(ee_bodies) + 3 + 3
    if int(cfg["feature_dim"]) != expected_feature_dim:
        raise ValueError(
            f"Checkpoint profile {profile!r} expects {expected_feature_dim} features, "
            f"got {cfg['feature_dim']}."
        )
    model = DiffusionDenoiser(int(cfg["feature_dim"]), int(cfg["window_size"]), int(cfg.get("d_model", 256)), int(cfg.get("nhead", 8)), int(cfg.get("num_layers", 2)), float(cfg.get("dropout", 0.0))).to(device)
    model.load_state_dict(ckpt.get("model_ema") or ckpt["model"])
    model.eval().requires_grad_(False)
    return model, DDPMScheduler(int(cfg.get("num_timesteps", 50))).to(device), torch.as_tensor(np.asarray(ckpt["q_low"], dtype=np.float32), device=device), torch.as_tensor(np.asarray(ckpt["q_high"], dtype=np.float32), device=device), int(cfg["window_size"]), profile


class MotionFeatureBuffer:
    def __init__(self, num_envs: int, window_size: int, device: torch.device, profile: str):
        self.joint_names, self.ee_body_names = FEATURE_PROFILES[profile]
        self.window_size = window_size
        self.root_pos = torch.zeros(num_envs, window_size, 3, device=device)
        self.root_quat = torch.zeros(num_envs, window_size, 4, device=device)
        self.root_quat[..., 0] = 1.0
        self.root_lin_vel = torch.zeros_like(self.root_pos)
        self.root_ang_vel = torch.zeros_like(self.root_pos)
        self.ee_pos = torch.zeros(num_envs, window_size, len(self.ee_body_names), 3, device=device)
        self.joint_pos = torch.zeros(num_envs, window_size, len(self.joint_names), device=device)

    def _write(self, ids: torch.Tensor | slice, frame: tuple[torch.Tensor, ...]) -> None:
        root_pos, root_quat, root_lin_vel, root_ang_vel, ee_pos, joint_pos = frame
        self.root_pos[ids, -1] = root_pos
        self.root_quat[ids, -1] = root_quat
        self.root_lin_vel[ids, -1] = root_lin_vel
        self.root_ang_vel[ids, -1] = root_ang_vel
        self.ee_pos[ids, -1] = ee_pos
        self.joint_pos[ids, -1] = joint_pos

    def reset(self, env_ids: torch.Tensor, frame: tuple[torch.Tensor, ...]) -> None:
        for value, current in zip(frame, (self.root_pos, self.root_quat, self.root_lin_vel, self.root_ang_vel, self.ee_pos, self.joint_pos)):
            current[env_ids] = value[:, None]

    def update(self, frame: tuple[torch.Tensor, ...]) -> None:
        for current in (self.root_pos, self.root_quat, self.root_lin_vel, self.root_ang_vel, self.ee_pos, self.joint_pos):
            current.copy_(torch.roll(current, shifts=-1, dims=1))
        self._write(slice(None), frame)

    def features(self) -> torch.Tensor:
        n, w = self.root_pos.shape[:2]
        yaw_t = yaw_quat(self.root_quat[:, -1])
        yaw_tw = yaw_t[:, None].expand(n, w, 4).reshape(-1, 4)
        root_offset = quat_rotate_inverse(yaw_tw, (self.root_pos - self.root_pos[:, -1:]).reshape(-1, 3)).reshape(n, w, 3)
        root_offset[..., 2] = self.root_pos[..., 2]
        root_rot = quat_mul(quat_conjugate(yaw_tw), self.root_quat.reshape(-1, 4)).reshape(n, w, 4)
        mat = matrix_from_quat(root_rot.reshape(-1, 4)).reshape(n, w, 3, 3)
        root_rot6d = torch.cat([mat[..., :, 0], mat[..., :, 2]], dim=-1)
        ee = self.ee_pos - self.root_pos[:, :, None]
        ee = quat_rotate_inverse(yaw_t[:, None, None].expand(n, w, len(self.ee_body_names), 4).reshape(-1, 4), ee.reshape(-1, 3)).reshape(n, w, -1)
        lin = quat_rotate_inverse(yaw_tw, self.root_lin_vel.reshape(-1, 3)).reshape(n, w, 3)
        ang = quat_rotate_inverse(yaw_tw, self.root_ang_vel.reshape(-1, 3)).reshape(n, w, 3)
        return torch.cat([root_offset, root_rot6d, self.joint_pos, ee, lin, ang], dim=-1)
