"""Deterministic object-coordinate correction for a frozen flow field."""

import torch
from torch import nn


class ResidualPolicy(nn.Module):
    def __init__(self, feature_dim: int, geom_dim: int, hidden_dim: int = 256,
                 residual_scale: float = 1.0, feature_indices: list[int] | None = None,
                 endpoint_feedback: bool = False):
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.endpoint_gain = nn.Parameter(torch.zeros(3)) if endpoint_feedback else None
        mask = torch.ones(feature_dim)
        if feature_indices is not None:
            mask.zero_()
            mask[feature_indices] = 1.0
        self.register_buffer("action_mask", mask)
        self.backbone = nn.Sequential(
            nn.Linear(feature_dim + 1 + geom_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.residual_head = nn.Linear(hidden_dim, feature_dim)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                geom: torch.Tensor, cond_steps: int = 0) -> torch.Tensor:
        batch, frames, _features = x.shape
        time = t.reshape(batch, 1, 1).expand(batch, frames, 1)
        shape = geom[:, None, :].expand(batch, frames, -1)
        residual = self.residual_scale * torch.tanh(
            self.residual_head(self.backbone(torch.cat((x, time, shape), dim=-1)))
        )
        residual = residual * self.action_mask
        if cond_steps:
            residual = torch.cat((torch.zeros_like(residual[:, :cond_steps]),
                                  residual[:, cond_steps:]), dim=1)
        return residual
