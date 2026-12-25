"""CALM-style conditional discriminator over object-frame contact trajectories."""
from __future__ import annotations

import hashlib
import numpy as np
import torch
from torch import nn

from active_adaptation.utils.math import quat_rotate_inverse


class ConditionalContactDiscriminator(nn.Module):
    def __init__(self, trajectory_dim: int, condition_dim: int):
        super().__init__()
        self.trajectory = nn.Sequential(nn.Linear(trajectory_dim, 256), nn.LeakyReLU(0.2),
                                        nn.Linear(256, 128), nn.LeakyReLU(0.2))
        self.condition = nn.Sequential(nn.Linear(condition_dim, 128), nn.LeakyReLU(0.2),
                                       nn.Linear(128, 128), nn.LeakyReLU(0.2))
        self.head = nn.Sequential(nn.Linear(256, 128), nn.LeakyReLU(0.2), nn.Linear(128, 1))

    def forward(self, trajectory, condition):
        shape = trajectory.shape[:-1]
        t = self.trajectory(trajectory.reshape(-1, trajectory.shape[-1]))
        c = self.condition(condition.reshape(-1, condition.shape[-1]))
        return self.head(torch.cat((t, c), dim=-1)).reshape(*shape, 1)


def reference_contact_examples(motion, bank_path: str, device: str, history: int = 4):
    """Matched real reference windows and reconstructed clip conditions."""
    with open(motion.motion_path, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with np.load(bank_path, allow_pickle=False) as bank:
        if str(bank["motion_sha256"]) != digest or str(bank["mode"]) != "reconstruct":
            raise ValueError("Discriminator positive bank must reconstruct this motion file")
        names = list(bank["contact_body_names"])
        reference_indices = bank["reference_indices"] if "reference_indices" in bank else np.arange(len(bank["contact_mask"]))
        if not np.array_equal(reference_indices, np.arange(motion.num_clips // (2 if motion.symmetry_augmentation else 1))):
            raise ValueError("Positive bank must have exactly one entry per original clip")
        condition = torch.cat((torch.as_tensor(bank["contact_pos_obj"], device=device),
                               torch.as_tensor(bank["approach_vel_obj"], device=device),
                               torch.as_tensor(bank["contact_mask"], device=device)[..., None]), dim=-1).flatten(1)
    original_count = len(condition)
    body_ids = torch.tensor([motion.body_names.index(name) for name in names], device=device)
    trajectories = []
    conditions = []
    for clip_id in range(motion.num_clips):
        start = int(motion.clip_starts[clip_id])
        length = int(motion.clip_lengths[clip_id])
        labels = motion.contact_label[start:start + length][:, body_ids]
        onset = int((labels > 0).any(dim=-1).nonzero(as_tuple=False)[0])
        selected = torch.unique(torch.cat((torch.linspace(0, max(onset - 1, 0), 16, device=device).long(),
                                           torch.arange(max(0, onset - 8), onset + 1, device=device))))
        for local in selected:
            frames = start + torch.arange(int(local) - history + 1, int(local) + 1, device=device).clamp_min(0)
            obj_pos = motion.object_pos_w[frames]
            obj_quat = motion.object_quat_w[frames][:, None].expand(-1, len(names), -1)
            pos = quat_rotate_inverse(obj_quat, motion._body_pos_w[frames][:, body_ids] - obj_pos[:, None])
            vel = quat_rotate_inverse(obj_quat, motion._body_lin_vel_w[frames][:, body_ids] - motion.object_lin_vel_w[frames, None])
            hit = (motion.contact_label[frames][:, body_ids] > 0).float()[..., None]
            trajectories.append(torch.cat((pos, vel, hit), dim=-1).flatten())
            conditions.append(clip_id)
    trajectories = torch.stack(trajectories)
    if motion.symmetry_augmentation:
        perm = torch.tensor([names.index(motion.spatial_symmetry_mapping[name]) for name in names], device=device)
        condition_view = condition.reshape(original_count, len(names), 7)
        mirrored = condition_view[:, perm].clone()
        mirrored[..., :3] *= mirrored.new_tensor([1, -1, 1])
        mirrored[..., 3:6] *= mirrored.new_tensor([1, -1, 1])
        condition = torch.cat((condition, mirrored.flatten(1)))
    return trajectories.float(), condition[conditions].float()
