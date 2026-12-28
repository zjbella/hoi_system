"""Composable trajectory rewards for simulator-based post-training.

The simulator owns rollout and measurements.  Reward terms own only the
mapping from named ``[batch, time]`` signals to a terminal return.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol

import torch


@dataclass(frozen=True)
class RewardOutput:
    terminal: torch.Tensor
    per_frame: torch.Tensor
    metrics: dict[str, float]


class TrajectoryReward(Protocol):
    required_signals: frozenset[str]

    def __call__(self, signals: Mapping[str, torch.Tensor]) -> RewardOutput: ...


def _signal(signals: Mapping[str, torch.Tensor], name: str) -> torch.Tensor:
    if name not in signals:
        raise KeyError(f"Reward requires simulator signal {name!r}.")
    value = signals[name]
    if value.ndim != 2:
        raise ValueError(f"Signal {name!r} must be [batch,time], got {value.shape}.")
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"Signal {name!r} contains a non-finite value.")
    return value


class MaxPenetrationReward:
    """Penalize the deepest object/terrain penetration in each trajectory."""

    required_signals = frozenset({"ground_penetration"})

    def __init__(self, scale: float = 0.01, success_tolerance: float = 0.005):
        if scale <= 0 or success_tolerance < 0:
            raise ValueError("scale must be positive and tolerance non-negative")
        self.scale = float(scale)
        self.success_tolerance = float(success_tolerance)

    def __call__(self, signals: Mapping[str, torch.Tensor]) -> RewardOutput:
        penetration = _signal(signals, "ground_penetration").clamp_min(0)
        max_penetration = penetration.amax(dim=1)
        # Unlike an exponential score, this remains ordered for severe
        # failures. Valid trajectories have the optimum return exactly zero.
        per_frame = -torch.log1p(penetration / self.scale)
        terminal = -torch.log1p(max_penetration / self.scale)
        return RewardOutput(
            terminal=terminal,
            per_frame=per_frame,
            metrics={
                "ground_penetration_mean": penetration.mean().item(),
                "ground_penetration_max": penetration.max().item(),
                "ground_penetration_terminal_cost_mean": -terminal.mean().item(),
                "ground_penetration_success_rate": (
                    max_penetration < self.success_tolerance
                ).float().mean().item(),
            },
        )


class ObjectPositionDriftReward:
    """Penalize pre-contact xyz displacement from the pinned first frame."""

    required_signals = frozenset({"object_position_drift"})

    def __init__(self, scale: float = 0.05):
        if scale <= 0:
            raise ValueError("scale must be positive")
        self.scale = float(scale)

    def __call__(self, signals: Mapping[str, torch.Tensor]) -> RewardOutput:
        drift = _signal(signals, "object_position_drift").clamp_min(0)
        per_frame = -drift / self.scale
        return RewardOutput(
            terminal=per_frame.mean(dim=1),
            per_frame=per_frame,
            metrics={"object_position_drift_mean_m": drift.mean().item()},
        )


class PrematureContactReward:
    """Penalize robot/object overlap and contact before the contact onset."""

    required_signals = frozenset({"robot_object_penetration", "robot_object_contact"})

    def __init__(self, scale: float = 0.01, contact_cost: float = 0.1):
        if scale <= 0 or contact_cost < 0:
            raise ValueError("scale must be positive and contact_cost non-negative")
        self.scale = float(scale)
        self.contact_cost = float(contact_cost)

    def __call__(self, signals: Mapping[str, torch.Tensor]) -> RewardOutput:
        penetration = _signal(signals, "robot_object_penetration").clamp_min(0)
        contact = _signal(signals, "robot_object_contact").clamp(0, 1)
        per_frame = -torch.log1p(penetration / self.scale) - self.contact_cost * contact
        return RewardOutput(
            terminal=per_frame.mean(dim=1),
            per_frame=per_frame,
            metrics={
                "robot_object_penetration_mean_m": penetration.mean().item(),
                "robot_object_contact_fraction": contact.mean().item(),
            },
        )


class WeightedReward:
    """Weighted sum of independent reward terms with namespaced metrics."""

    def __init__(self, terms: Mapping[str, tuple[float, TrajectoryReward]]):
        if not terms:
            raise ValueError("At least one reward term is required.")
        self.terms = dict(terms)
        self.required_signals = frozenset().union(
            *(term.required_signals for _weight, term in self.terms.values())
        )

    def __call__(self, signals: Mapping[str, torch.Tensor]) -> RewardOutput:
        terminal = None
        per_frame = None
        metrics: dict[str, float] = {}
        for name, (weight, term) in self.terms.items():
            output = term(signals)
            weighted_terminal = float(weight) * output.terminal
            weighted_per_frame = float(weight) * output.per_frame
            terminal = weighted_terminal if terminal is None else terminal + weighted_terminal
            per_frame = weighted_per_frame if per_frame is None else per_frame + weighted_per_frame
            metrics.update({f"{name}/{key}": value for key, value in output.metrics.items()})
        assert terminal is not None and per_frame is not None
        return RewardOutput(terminal=terminal, per_frame=per_frame, metrics=metrics)
