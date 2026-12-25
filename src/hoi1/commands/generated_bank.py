from __future__ import annotations

import hashlib

import numpy as np
import torch

from active_adaptation.utils.symmetry import (
    cartesian_space_symmetry,
    joint_space_symmetry,
)

from hoi1.commands.data import (
    _mirror_pose_in_anchor_frame,
    _reflect_quat_w,
    _symmetry_proxy,
)


class GeneratedMotionBank:
    """Generated pre-interaction motion bank.

    Sequence arrays are indexed by:
        [bank_sample, generated_frame, ...]

    Terminal arrays are indexed by:
        [bank_sample, ...]

    If MotionLoader uses symmetry augmentation, mirrored samples are
    automatically appended to this bank.
    """

    SEQUENCE_KEYS = (
        "joint_pos_seq",
        "root_pos_w_seq",
        "root_quat_w_seq",
        "object_pos_w_seq",
        "object_quat_w_seq",
        "body_pos_w_seq",
        "body_lin_vel_w_seq",
    )

    def __init__(
        self,
        path: str,
        motion,
        device: torch.device,
    ):
        self.path = str(path)
        self.device = device

        # ----------------------------------------------------------
        # Load and validate generated bank
        # ----------------------------------------------------------
        with open(motion.motion_path, "rb") as f:
            motion_digest = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()

        with np.load(path, allow_pickle=False) as data:
            if str(data["motion_sha256"]) != motion_digest:
                raise ValueError(
                    "Generated bank belongs to another motion file."
                )

            self.joint_names = list(data["joint_names"])
            self.body_names = list(data["body_names"])
            self.contact_body_names = list(data["contact_body_names"])

            if self.joint_names != motion.joint_names:
                raise ValueError("Joint order mismatch.")

            if not set(self.body_names).issubset(motion.body_names):
                raise ValueError(
                    "Generated body names are not a subset of MotionLoader body names."
                )

            self.reference_indices = torch.as_tensor(
                data["reference_indices"],
                dtype=torch.long,
                device=self.device,
            )

            self.reference_window_start = torch.as_tensor(
                data["reference_window_start"],
                dtype=torch.long,
                device=self.device,
            )

            self.reference_window_end = torch.as_tensor(
                data["reference_window_end"],
                dtype=torch.long,
                device=self.device,
            )

            self.frame_stride = int(
                data["reference_frame_stride"]
            )

            if self.frame_stride <= 0:
                raise ValueError(
                    "Invalid reference_frame_stride."
                )

            self.seq = {
                key: torch.as_tensor(
                    data[key],
                    dtype=torch.float32,
                    device=self.device,
                )
                for key in self.SEQUENCE_KEYS
            }

            self.contact_mask = torch.as_tensor(
                data["contact_mask"],
                dtype=torch.float32,
                device=self.device,
            )

        self.num_samples, self.num_frames = (
            self.seq["joint_pos_seq"].shape[:2]
        )

        self.original_num_samples = self.num_samples

        if self.reference_indices.shape != (self.num_samples,):
            raise ValueError(
                "Invalid reference_indices shape."
            )

        if self.reference_window_start.shape != (self.num_samples,):
            raise ValueError(
                "Invalid reference_window_start shape."
            )

        if self.reference_window_end.shape != (self.num_samples,):
            raise ValueError(
                "Invalid reference_window_end shape."
            )

        for key, value in self.seq.items():
            if value.shape[:2] != (
                self.num_samples,
                self.num_frames,
            ):
                raise ValueError(
                    f"Invalid sequence shape for {key}."
                )

            if not torch.isfinite(value).all():
                raise ValueError(
                    f"Non-finite values in {key}."
                )

        if self.contact_mask.shape != (
            self.num_samples,
            len(self.contact_body_names),
        ):
            raise ValueError(
                "Invalid contact_mask shape: "
                f"{tuple(self.contact_mask.shape)}."
            )

        if not torch.isfinite(self.contact_mask).all():
            raise ValueError(
                "Non-finite values in contact_mask."
            )

        # The exporter is expected to contain original clips only.
        num_original_motion_clips = (
            motion.num_clips // 2
            if motion.symmetry_augmentation
            else motion.num_clips
        )

        if motion.symmetry_augmentation:
            if motion.num_clips != 2 * num_original_motion_clips:
                raise ValueError(
                    "Unexpected MotionLoader clip count under symmetry augmentation."
                )

        if (
            self.reference_indices.numel() > 0
            and (
                self.reference_indices.min() < 0
                or self.reference_indices.max()
                >= num_original_motion_clips
            )
        ):
            raise ValueError(
                "Generated bank reference_indices must refer to original clips. "
                f"Expected IDs in [0, {num_original_motion_clips - 1}]."
            )

        # ----------------------------------------------------------
        # Append mirrored generated samples when needed
        # ----------------------------------------------------------
        self.has_mirrored_samples = False

        if motion.symmetry_augmentation:
            self._append_mirrored_samples(motion)

        self.num_samples = int(self.reference_indices.numel())

        # ----------------------------------------------------------
        # Build reference -> bank sample mapping
        # ----------------------------------------------------------
        self._build_reference_to_sample(motion.num_clips)

        print(
            "[GeneratedMotionBank] "
            f"original_samples={self.original_num_samples}, "
            f"total_samples={self.num_samples}, "
            f"mirrored={self.has_mirrored_samples}"
        )

    # ==============================================================
    # Symmetry augmentation
    # ==============================================================

    def _append_mirrored_samples(self, motion) -> None:
        """Append mirrored copies of all generated samples.

        The generated target is mirrored using the same transformations
        as MotionLoader._concat_mirrored_trajectories().
        """

        if self.has_mirrored_samples:
            raise RuntimeError(
                "GeneratedMotionBank has already been mirrored."
            )

        n_original_clips = motion.num_clips // 2

        if motion.num_clips != 2 * n_original_clips:
            raise ValueError(
                "MotionLoader does not contain exactly original + mirrored clips."
            )

        # ----------------------------------------------------------
        # Construct symmetry transforms using MotionLoader metadata
        # ----------------------------------------------------------
        proxy = _symmetry_proxy(
            self.joint_names,
            self.body_names,
            motion.joint_symmetry_mapping,
            motion.spatial_symmetry_mapping,
        )

        joint_tf = joint_space_symmetry(
            proxy,
            self.joint_names,
        ).to(self.device)

        body_pos_tf = cartesian_space_symmetry(
            proxy,
            self.body_names,
            sign=(1, -1, 1),
        ).to(self.device)

        body_vel_tf = body_pos_tf

        body_perm = (
            body_pos_tf.perm
            .view(len(self.body_names), 3)[:, 0] // 3
        )

        # Contact labels are scalar values, so only permute body indices.
        # Contact mask is a scalar per body, so only permute body indices.
        contact_name_to_idx = {
            name: i for i, name in enumerate(self.contact_body_names)
        }

        contact_perm = []
        for name in self.contact_body_names:
            mirrored_name = motion.spatial_symmetry_mapping.get(name)

            if mirrored_name is None:
                raise ValueError(
                    f"Missing spatial symmetry mapping for contact body {name!r}."
                )

            if mirrored_name not in contact_name_to_idx:
                raise ValueError(
                    f"Mirrored contact body {mirrored_name!r} of {name!r} "
                    f"is not present in contact_body_names."
                )

            contact_perm.append(contact_name_to_idx[mirrored_name])

        contact_perm = torch.tensor(
            contact_perm,
            dtype=torch.long,
            device=self.device,
        )

        # ----------------------------------------------------------
        # Validate body symmetry mapping
        # ----------------------------------------------------------
        body_name_to_idx = {
            name: idx
            for idx, name in enumerate(self.body_names)
        }

        for name in self.body_names:
            counterpart = motion.spatial_symmetry_mapping.get(name)

            if counterpart not in body_name_to_idx:
                raise ValueError(
                    f"Missing mirrored body {counterpart!r} "
                    f"for generated body {name!r}."
                )

        contact_name_to_idx = {
            name: idx
            for idx, name in enumerate(self.contact_body_names)
        }

        for name in self.contact_body_names:
            counterpart = motion.spatial_symmetry_mapping.get(name)

            if counterpart not in contact_name_to_idx:
                raise ValueError(
                    f"Missing mirrored contact body {counterpart!r} "
                    f"for {name!r}. Ensure contact_body_names contains "
                    "both left and right counterparts."
                )

        # ----------------------------------------------------------
        # 1. Joint positions
        # ----------------------------------------------------------
        joint_pos_m = joint_tf(
            self.seq["joint_pos_seq"]
        )

        # ----------------------------------------------------------
        # 2. Root position and orientation
        # ----------------------------------------------------------
        root_pos_m = self.seq["root_pos_w_seq"].clone()
        root_pos_m[..., 1] *= -1.0

        root_quat_m = _reflect_quat_w(
            self.seq["root_quat_w_seq"]
        )

        # ----------------------------------------------------------
        # 3. Body positions and linear velocities
        # ----------------------------------------------------------
        body_pos = self.seq["body_pos_w_seq"]
        body_lin_vel = self.seq["body_lin_vel_w_seq"]

        num_samples, num_frames, num_bodies, xyz = body_pos.shape

        if num_bodies != len(self.body_names) or xyz != 3:
            raise ValueError(
                f"Unexpected body_pos_w_seq shape: {body_pos.shape}, "
                f"expected [N, T, {len(self.body_names)}, 3]."
            )

        if body_lin_vel.shape != body_pos.shape:
            raise ValueError(
                f"body_lin_vel_w_seq shape {body_lin_vel.shape} "
                f"does not match body_pos_w_seq shape {body_pos.shape}."
            )

        # cartesian_space_symmetry expects [..., num_bodies * 3].
        body_pos_flat = body_pos.reshape(num_samples, num_frames, -1)
        body_lin_vel_flat = body_lin_vel.reshape(num_samples, num_frames, -1)

        body_pos_m = body_pos_tf(body_pos_flat).reshape(
            num_samples, num_frames, num_bodies, 3
        )

        body_lin_vel_m = body_vel_tf(body_lin_vel_flat).reshape(
            num_samples, num_frames, num_bodies, 3
        )

        # ----------------------------------------------------------
        # 4. Body ordering for object anchor
        # ----------------------------------------------------------
        if "pelvis" not in self.body_names:
            raise ValueError(
                "Generated body_names must contain 'pelvis' "
                "to mirror object poses."
            )

        pelvis_idx = self.body_names.index("pelvis")

        # ----------------------------------------------------------
        # 5. Find the corresponding original and mirrored pelvis poses
        #    for every generated frame.
        #
        #    reference_window_start/end are original clip-local frame
        #    indices, not global MotionLoader frame indices.
        # ----------------------------------------------------------
        ref_ids = self.reference_indices

        if ref_ids.numel() == 0:
            raise ValueError(
                "Cannot mirror an empty generated motion bank."
            )

        local_times = (
            self.reference_window_start[:, None]
            + torch.arange(
                self.num_frames,
                dtype=torch.long,
                device=self.device,
            )[None, :] * self.frame_stride
        )

        local_times = torch.minimum(
            local_times,
            self.reference_window_end[:, None],
        )

        # Original clip IDs and their mirrored counterparts.
        original_clip_ids = ref_ids
        mirrored_clip_ids = ref_ids + n_original_clips

        if mirrored_clip_ids.max() >= motion.num_clips:
            raise ValueError(
                "Mirrored clip IDs exceed MotionLoader clip count."
            )

        # MotionLoader global frame indices.
        original_global_frames = (
            motion.clip_starts[original_clip_ids, None]
            + local_times
        )

        mirrored_global_frames = (
            motion.clip_starts[mirrored_clip_ids, None]
            + local_times
        )

        # Pelvis poses from original and mirrored MotionLoader clips.
        anchor_pos = motion._body_pos_w[
            original_global_frames,
            pelvis_idx,
        ]

        anchor_quat = motion._body_quat_w[
            original_global_frames,
            pelvis_idx,
        ]

        anchor_pos_m = motion._body_pos_w[
            mirrored_global_frames,
            pelvis_idx,
        ]

        anchor_quat_m = motion._body_quat_w[
            mirrored_global_frames,
            pelvis_idx,
        ]

        # ----------------------------------------------------------
        # 6. Object pose
        #
        #    Important: use the same anchor-relative transformation
        #    as MotionLoader. Do not simply negate object world y.
        # ----------------------------------------------------------
        object_pos_m, object_quat_m = (
            _mirror_pose_in_anchor_frame(
                anchor_pos,
                anchor_quat,
                anchor_pos_m,
                anchor_quat_m,
                self.seq["object_pos_w_seq"],
                self.seq["object_quat_w_seq"],
                object_up_axis=motion.object_up_axis,
            )
        )

        # ----------------------------------------------------------
        # 7. Contact mask
        # ----------------------------------------------------------
        contact_mask_m = self.contact_mask[:, contact_perm]

        # ----------------------------------------------------------
        # Append mirrored sequences
        # ----------------------------------------------------------
        mirrored_seq = {
            "joint_pos_seq": joint_pos_m,
            "root_pos_w_seq": root_pos_m,
            "root_quat_w_seq": root_quat_m,
            "object_pos_w_seq": object_pos_m,
            "object_quat_w_seq": object_quat_m,
            "body_pos_w_seq": body_pos_m,
            "body_lin_vel_w_seq": body_lin_vel_m,
        }

        for key in self.SEQUENCE_KEYS:
            self.seq[key] = torch.cat(
                [
                    self.seq[key],
                    mirrored_seq[key],
                ],
                dim=0,
            )

        self.contact_mask = torch.cat(
            [
                self.contact_mask,
                contact_mask_m,
            ],
            dim=0,
        )

        # ----------------------------------------------------------
        # Append mirrored metadata
        # ----------------------------------------------------------
        self.reference_indices = torch.cat(
            [
                self.reference_indices,
                ref_ids + n_original_clips,
            ],
            dim=0,
        )

        self.reference_window_start = torch.cat(
            [
                self.reference_window_start,
                self.reference_window_start.clone(),
            ],
            dim=0,
        )

        self.reference_window_end = torch.cat(
            [
                self.reference_window_end,
                self.reference_window_end.clone(),
            ],
            dim=0,
        )

        self.has_mirrored_samples = True

    # ==============================================================
    # Reference lookup
    # ==============================================================

    def _build_reference_to_sample(self, num_clips: int) -> None:
        # Resolve the same first candidate once, including mirrored IDs.
        lookup = [-1] * num_clips
        for i, ref in enumerate(self.reference_indices.tolist()):
            if lookup[ref] < 0:
                lookup[ref] = i
        if -1 in lookup:
            raise ValueError(f"Missing bank entry for clip {lookup.index(-1)}")
        self._first = torch.tensor(lookup, device=self.device, dtype=torch.long)

    def sample_for_reference(self, reference_ids: torch.Tensor) -> torch.Tensor:
        return self._first[reference_ids]

    # ==============================================================
    # Frame indexing
    # ==============================================================

    def generated_frame_index(
        self,
        reference_local_time: torch.Tensor,
        sample_ids: torch.Tensor,
    ):
        start = self.reference_window_start[sample_ids]
        end = self.reference_window_end[sample_ids]

        valid = (
            (reference_local_time >= start)
            & (reference_local_time <= end)
        )

        crop_local_time = reference_local_time - start

        frame_ids = torch.div(
            crop_local_time,
            self.frame_stride,
            rounding_mode="floor",
        )

        frame_ids = frame_ids.clamp(
            min=0,
            max=self.num_frames - 1,
        )

        return frame_ids, valid

    # ==============================================================
    # Sequence access
    # ==============================================================

    def get_sequence(
        self,
        key: str,
        sample_ids: torch.Tensor,
    ):
        return self.seq[key][sample_ids]

    def get_terminal(
        self,
        key: str,
        sample_ids: torch.Tensor,
    ):
        return self.seq[key][sample_ids, -1]