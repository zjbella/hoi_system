from __future__ import annotations

import torch

from active_adaptation.utils.math import matrix_from_quat, quat_conjugate, quat_mul, quat_rotate_inverse

# Batch layouts (both must work in compute / fcompute):
#   step:    future_frame_idx [N, L],     origins/anchor [N, *]
#   stacked: future_frame_idx [N, T, L],  origins/anchor [N, T, *]
# Leading dims ``...`` match ``future_frame_idx.shape[:-1]``; ``L`` is the
# future-offset axis. Outputs flatten spatial features only:
#   step → [N, F], stacked → [N, T, F].


def _pos_quat_to_frame_b(
    anchor_pos_w: torch.Tensor,
    anchor_quat_w: torch.Tensor,
    target_pos_w: torch.Tensor,
    target_quat_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    pos_b = quat_rotate_inverse(anchor_quat_w, target_pos_w - anchor_pos_w)
    quat_b = quat_mul(quat_conjugate(anchor_quat_w), target_quat_w)
    return pos_b, quat_b


def _flatten_feature(x: torch.Tensor, n_spatial: int) -> torch.Tensor:
    """Flatten the last ``n_spatial`` dims; keep any leading batch dims (N or N,T)."""
    return x.reshape(*x.shape[:-n_spatial], -1)


def _expand_anchor_to(anchor: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Broadcast ``anchor`` ``[..., C]`` onto ``like`` ``[..., L, ..., C]``."""
    # Insert singleton dims between batch and channel to match ``like``.
    n_insert = like.ndim - anchor.ndim
    for _ in range(n_insert):
        anchor = anchor.unsqueeze(-2)
    return anchor.expand_as(like)


def _gather_future_body_pos_quat(
    motion,
    future_frame_idx: torch.Tensor,  # [..., L]
    motion_body_indices: torch.Tensor,
    env_origins: torch.Tensor,  # [..., 3]
) -> tuple[torch.Tensor, torch.Tensor]:
    future_pos = motion._body_pos_w[future_frame_idx][..., motion_body_indices, :]
    future_quat = motion._body_quat_w[future_frame_idx][..., motion_body_indices, :]
    # [..., 3] → [..., 1, 1, 3] for broadcast over (L, bodies)
    future_pos = future_pos + env_origins.unsqueeze(-2).unsqueeze(-2)
    return future_pos, future_quat


def compute_future_body_pos_b(
    motion,
    future_frame_idx: torch.Tensor,
    motion_body_indices: torch.Tensor,
    env_origins: torch.Tensor,
    anchor_pos_w: torch.Tensor,
    anchor_quat_w: torch.Tensor,
    *,
    relative: bool = False,
    current_body_pos: torch.Tensor | None = None,
) -> torch.Tensor:
    future_pos, future_quat = _gather_future_body_pos_quat(
        motion, future_frame_idx, motion_body_indices, env_origins
    )
    if relative:
        if current_body_pos is None:
            raise ValueError("current_body_pos is required when relative=True")
        # current: [..., B, 3] → [..., 1, B, 3] over L
        future_pos = future_pos - current_body_pos.unsqueeze(-3)
    # future: [..., L, B, 3|4]
    anchor_pos = _expand_anchor_to(anchor_pos_w, future_pos)
    anchor_quat = _expand_anchor_to(anchor_quat_w, future_quat)
    pos_b, _ = _pos_quat_to_frame_b(anchor_pos, anchor_quat, future_pos, future_quat)
    return _flatten_feature(pos_b, 3)  # flatten L, B, 3


def compute_future_body_ori_b(
    motion,
    future_frame_idx: torch.Tensor,
    motion_body_indices: torch.Tensor,
    env_origins: torch.Tensor,
    anchor_pos_w: torch.Tensor,
    anchor_quat_w: torch.Tensor,
) -> torch.Tensor:
    future_pos, future_quat = _gather_future_body_pos_quat(
        motion, future_frame_idx, motion_body_indices, env_origins
    )
    anchor_pos = _expand_anchor_to(anchor_pos_w, future_pos)
    anchor_quat = _expand_anchor_to(anchor_quat_w, future_quat)
    _, quat_b = _pos_quat_to_frame_b(anchor_pos, anchor_quat, future_pos, future_quat)
    mat = matrix_from_quat(quat_b)
    # [..., L, B, 3, 2] → flatten L, B, 6
    return _flatten_feature(mat[..., :2], 4)


def _gather_future_anchor_pos_quat(
    motion,
    future_frame_idx: torch.Tensor,  # [..., L]
    motion_anchor_index: int,
    env_origins: torch.Tensor,  # [..., 3]
) -> tuple[torch.Tensor, torch.Tensor]:
    future_pos = (
        motion._body_pos_w[future_frame_idx, motion_anchor_index]
        + env_origins.unsqueeze(-2)
    )
    future_quat = motion._body_quat_w[future_frame_idx, motion_anchor_index]
    return future_pos, future_quat


def compute_future_anchor_pos_b(
    motion,
    future_frame_idx: torch.Tensor,
    motion_anchor_index: int,
    env_origins: torch.Tensor,
    anchor_pos_w: torch.Tensor,
    anchor_quat_w: torch.Tensor,
) -> torch.Tensor:
    future_pos, future_quat = _gather_future_anchor_pos_quat(
        motion, future_frame_idx, motion_anchor_index, env_origins
    )
    # future: [..., L, 3|4]
    robot_anchor_pos = _expand_anchor_to(anchor_pos_w, future_pos)
    robot_anchor_quat = _expand_anchor_to(anchor_quat_w, future_quat)
    pos_b, _ = _pos_quat_to_frame_b(
        robot_anchor_pos, robot_anchor_quat, future_pos, future_quat
    )
    return _flatten_feature(pos_b, 2)  # flatten L, 3


def compute_future_anchor_ori_b(
    motion,
    future_frame_idx: torch.Tensor,
    motion_anchor_index: int,
    env_origins: torch.Tensor,
    anchor_pos_w: torch.Tensor,
    anchor_quat_w: torch.Tensor,
) -> torch.Tensor:
    future_pos, future_quat = _gather_future_anchor_pos_quat(
        motion, future_frame_idx, motion_anchor_index, env_origins
    )
    robot_anchor_pos = _expand_anchor_to(anchor_pos_w, future_pos)
    robot_anchor_quat = _expand_anchor_to(anchor_quat_w, future_quat)
    _, quat_b = _pos_quat_to_frame_b(
        robot_anchor_pos, robot_anchor_quat, future_pos, future_quat
    )
    mat = matrix_from_quat(quat_b)
    # [..., L, 3, 2] → flatten L, 6
    return _flatten_feature(mat[..., :2], 3)


def _gather_future_obj_pos_quat(
    motion,
    future_frame_idx: torch.Tensor,  # [..., L]
    env_origins: torch.Tensor,  # [..., 3]
) -> tuple[torch.Tensor, torch.Tensor]:
    future_pos = motion.object_pos_w[future_frame_idx] + env_origins.unsqueeze(-2)
    future_quat = motion.object_quat_w[future_frame_idx]
    return future_pos, future_quat


def compute_future_obj_pos_b(
    motion,
    future_frame_idx: torch.Tensor,
    env_origins: torch.Tensor,
    anchor_pos_w: torch.Tensor,
    anchor_quat_w: torch.Tensor,
) -> torch.Tensor:
    future_pos, future_quat = _gather_future_obj_pos_quat(
        motion, future_frame_idx, env_origins
    )
    robot_anchor_pos = _expand_anchor_to(anchor_pos_w, future_pos)
    robot_anchor_quat = _expand_anchor_to(anchor_quat_w, future_quat)
    pos_b, _ = _pos_quat_to_frame_b(
        robot_anchor_pos, robot_anchor_quat, future_pos, future_quat
    )
    return _flatten_feature(pos_b, 2)  # flatten L, 3


def compute_future_obj_ori_b(
    motion,
    future_frame_idx: torch.Tensor,
    env_origins: torch.Tensor,
    anchor_pos_w: torch.Tensor,
    anchor_quat_w: torch.Tensor,
) -> torch.Tensor:
    future_pos, future_quat = _gather_future_obj_pos_quat(
        motion, future_frame_idx, env_origins
    )
    robot_anchor_pos = _expand_anchor_to(anchor_pos_w, future_pos)
    robot_anchor_quat = _expand_anchor_to(anchor_quat_w, future_quat)
    _, quat_b = _pos_quat_to_frame_b(
        robot_anchor_pos, robot_anchor_quat, future_pos, future_quat
    )
    mat = matrix_from_quat(quat_b)
    # [..., L, 3, 2] → flatten L, 6
    return _flatten_feature(mat[..., :2], 3)
