from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from hoi1.commands.data import MotionLoader


@dataclass
class GoalTarget:
    object_pos_w: torch.Tensor
    object_quat_w: torch.Tensor
    root_pos_w: torch.Tensor
    root_quat_w: torch.Tensor
    object_initial_pos_w: torch.Tensor
    object_initial_quat_w: torch.Tensor
    contact: torch.Tensor
    
def extract_goal_target(
    motion: MotionLoader,
    clip_ids: torch.Tensor,
    episode_origin: torch.Tensor,
    anchor_index: int,
) -> GoalTarget:
    terminal_idx = motion.frame_indices(
        clip_ids, motion.clip_lengths[clip_ids] - 1
    )
    return GoalTarget(
        object_pos_w=motion.object_pos_w[terminal_idx] + episode_origin,
        object_quat_w=motion.object_quat_w[terminal_idx],
        root_pos_w=motion._body_pos_w[terminal_idx, anchor_index] + episode_origin,
        root_quat_w=motion._body_quat_w[terminal_idx, anchor_index],
        object_initial_pos_w=motion.object_pos_w[
            motion.frame_indices(clip_ids, torch.zeros_like(clip_ids))
        ] + episode_origin,
        object_initial_quat_w=motion.object_quat_w[
            motion.frame_indices(clip_ids, torch.zeros_like(clip_ids))
        ],
        contact=motion.contact_label[terminal_idx],
    )

def extract_goal_from_motion_frame(
    motion: MotionLoader,
    clip_ids: torch.Tensor,
    local_frame_ids: torch.Tensor,
    episode_origin: torch.Tensor,
    anchor_index: int,
) -> GoalTarget:
    target_idx = motion.frame_indices(clip_ids, local_frame_ids)
    initial_idx = motion.frame_indices(clip_ids, torch.zeros_like(local_frame_ids))
    return GoalTarget(
        object_pos_w=motion.object_pos_w[target_idx] + episode_origin,
        object_quat_w=motion.object_quat_w[target_idx],
        root_pos_w=motion._body_pos_w[target_idx, anchor_index] + episode_origin,
        root_quat_w=motion._body_quat_w[target_idx, anchor_index],
        object_initial_pos_w=motion.object_pos_w[initial_idx] + episode_origin,
        object_initial_quat_w=motion.object_quat_w[initial_idx],
        contact=motion.contact_label[target_idx],
    )

def is_valid_goal_frame(
    motion: MotionLoader,
    clip_ids: torch.Tensor,
    local_frame_ids: torch.Tensor,
) -> torch.Tensor:
    frame_ids = motion.frame_indices(clip_ids, local_frame_ids)
    has_contact = (motion.contact_label[frame_ids] > 0).any(dim=-1)
    return has_contact
