from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
import hoi1

from active_adaptation.utils.math import (
    matrix_from_quat,
    quat_conjugate,
    quat_from_matrix,
    quat_mul,
    quat_rotate,
    quat_rotate_inverse,
)
from active_adaptation.utils.symmetry import (
    cartesian_space_symmetry,
    joint_space_symmetry,
    mirrored,
)


# Project root is aa-projects/object_hoi (parent of the installed ``src`` layout).
_project_root = Path(hoi1.__path__[0]).parent.parent
# Object meshes / USD / MJCF ship with the HF dataset under ``data/objects/``.
object_assets_dir = _project_root / "data" / "objects"


def _resolve_motion_path(motion_file: str) -> Path:
    motion_path = Path(motion_file).expanduser()
    candidate_paths = []

    if motion_path.is_absolute():
        candidate_paths.append(motion_path)
    else:
        candidate_paths.append(_project_root / motion_path)

    for candidate_path in candidate_paths:
        if candidate_path.is_file():
            return candidate_path.resolve()

    raise FileNotFoundError(
        f"Invalid motion file path: {motion_file}. "
        f"Tried: {[str(path) for path in candidate_paths]}"
    )


def _load_motion_meta(motion_path: Path) -> dict:
    meta_path = motion_path.parent / "meta.yaml"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Motion metadata not found next to {motion_path}: {meta_path}"
        )
    with meta_path.open("r") as f:
        meta = yaml.safe_load(f)
    for key in (
        "joint_names",
        "body_names",
        "finger_body_names",
        "joint_symmetry_mapping",
        "spatial_symmetry_mapping",
    ):
        if key not in meta:
            raise KeyError(f"Missing '{key}' in {meta_path}")
    return meta


def _parse_joint_symmetry_mapping(raw: dict) -> dict[str, tuple[int, str]]:
    mapping: dict[str, tuple[int, str]] = {}
    for name, value in raw.items():
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(
                f"joint_symmetry_mapping[{name!r}] must be [sign, counterpart], got {value!r}"
            )
        mapping[name] = (int(value[0]), str(value[1]))
    return mirrored(mapping)


def _parse_spatial_symmetry_mapping(raw: dict) -> dict[str, str]:
    mapping = {str(k): str(v) for k, v in raw.items()}
    return mirrored(mapping)


def _symmetry_proxy(
    joint_names: list[str],
    body_names: list[str],
    joint_symmetry_mapping: dict[str, tuple[int, str]],
    spatial_symmetry_mapping: dict[str, str],
) -> SimpleNamespace:
    """Minimal stand-in for an Articulation so symmetry helpers can be reused."""
    return SimpleNamespace(
        joint_names=joint_names,
        body_names=body_names,
        cfg=SimpleNamespace(
            joint_symmetry_mapping=joint_symmetry_mapping,
            spatial_symmetry_mapping=spatial_symmetry_mapping,
        ),
    )


def _reflect_quat_w(quat: torch.Tensor) -> torch.Tensor:
    """Mirror a Z-up body orientation about the XZ plane: ``R @ M @ R``.

    Used for robot links (URDF Z-up). Do **not** use for Y-up object meshes —
    that sends local +Y (object up) to world -Z.
    """
    mat = matrix_from_quat(quat)
    mat = mat.clone()
    mat[..., 1, :] *= -1.0
    mat[..., :, 1] *= -1.0
    return quat_from_matrix(mat)


def _reflect_object_quat(
    quat: torch.Tensor,
    object_up_axis: str = "y_up",
) -> torch.Tensor:
    """Mirror an object orientation about the XZ plane.

    The world reflection is ``M=diag(1,-1,1)``. A second local reflection is
    required to turn the improper matrix back into a proper rotation. Y-up
    objects reflect local Z, while Z-up objects reflect local Y.
    """
    if object_up_axis not in ("y_up", "z_up"):
        raise ValueError(
            f"object_up_axis must be 'y_up' or 'z_up', got {object_up_axis!r}"
        )

    mat = matrix_from_quat(quat)
    mat = mat.clone()
    mat[..., 1, :] *= -1.0
    local_reflection_axis = 2 if object_up_axis == "y_up" else 1
    mat[..., :, local_reflection_axis] *= -1.0
    return quat_from_matrix(mat)


def _mirror_pose_in_anchor_frame(
    anchor_pos_w: torch.Tensor,
    anchor_quat_w: torch.Tensor,
    anchor_pos_m: torch.Tensor,
    anchor_quat_m: torch.Tensor,
    target_pos_w: torch.Tensor,
    target_quat_w: torch.Tensor,
    object_up_axis: str = "y_up",
) -> tuple[torch.Tensor, torch.Tensor]:
    """LR-mirror an object pose about the anchor body, then place it on the mirrored anchor."""
    pos_b = quat_rotate_inverse(anchor_quat_w, target_pos_w - anchor_pos_w)
    quat_b = quat_mul(quat_conjugate(anchor_quat_w), target_quat_w)
    pos_b = pos_b * pos_b.new_tensor([1.0, -1.0, 1.0])
    quat_b = _reflect_object_quat(quat_b, object_up_axis=object_up_axis)
    pos_m = anchor_pos_m + quat_rotate(anchor_quat_m, pos_b)
    quat_m = quat_mul(anchor_quat_m, quat_b)
    return pos_m, quat_m


def _mirror_vec_in_anchor_frame(
    anchor_quat_w: torch.Tensor,
    anchor_quat_m: torch.Tensor,
    vec_w: torch.Tensor,
    signs: tuple[float, float, float],
) -> torch.Tensor:
    """Express a world vector in the anchor frame, apply LR signs, map to mirrored anchor."""
    vec_b = quat_rotate_inverse(anchor_quat_w, vec_w)
    vec_b = vec_b * vec_b.new_tensor(list(signs))
    return quat_rotate(anchor_quat_m, vec_b)


class MotionLoader:
    def __init__(
        self,
        motion_file: str,
        device: str = "cpu",
        symmetry_augmentation: bool = False,
        object_up_axis: str = "y_up",
    ):
        motion_path = _resolve_motion_path(motion_file)
        meta = _load_motion_meta(motion_path)
        self.motion_path = motion_path
        self.joint_names: list[str] = list(meta["joint_names"])
        self.body_names: list[str] = list(meta["body_names"])
        self.finger_body_names: list[str] = list(meta["finger_body_names"])
        self.joint_symmetry_mapping = _parse_joint_symmetry_mapping(
            meta["joint_symmetry_mapping"]
        )
        self.spatial_symmetry_mapping = _parse_spatial_symmetry_mapping(
            meta["spatial_symmetry_mapping"]
        )
        self.symmetry_augmentation = bool(symmetry_augmentation)
        self.object_up_axis = object_up_axis

        data = np.load(motion_path, allow_pickle=True)

        self.fps = int(data["fps"][0])
        self.joint_pos = torch.tensor(
            data["joint_pos"], dtype=torch.float32, device=device
        )
        self.joint_vel = torch.tensor(
            data["joint_vel"], dtype=torch.float32, device=device
        )
        self._body_pos_w = torch.tensor(
            data["body_pos_w"], dtype=torch.float32, device=device
        )
        self._body_quat_w = torch.tensor(
            data["body_quat_w"], dtype=torch.float32, device=device
        )
        self._body_lin_vel_w = torch.tensor(
            data["body_lin_vel_w"], dtype=torch.float32, device=device
        )
        self._body_ang_vel_w = torch.tensor(
            data["body_ang_vel_w"], dtype=torch.float32, device=device
        )

        self.clip_lengths = torch.tensor(data["motion_lengths"], dtype=torch.long, device=device)
        self.num_clips = int(self.clip_lengths.numel())
        self.clip_starts = torch.cat(
            [
                torch.zeros(1, dtype=torch.long, device=device),
                self.clip_lengths.cumsum(dim=0),
            ]
        )
        self.finger_indices = [self.body_names.index(name) for name in self.finger_body_names]
        self.finger_indices = torch.tensor(self.finger_indices, dtype=torch.long, device=device)

        self.object_pos_w = torch.tensor(data["object_pos_w"], dtype=torch.float32, device=device)
        self.object_quat_w = torch.tensor(data["object_quat_w"], dtype=torch.float32, device=device)
        self.object_lin_vel_w = torch.tensor(data["object_lin_vel_w"], dtype=torch.float32, device=device)
        self.object_ang_vel_w = torch.tensor(data["object_ang_vel_w"], dtype=torch.float32, device=device)

        self.contact_label = torch.tensor(data["contact_label"], dtype=torch.float32, device=device)

        if self.symmetry_augmentation:
            self._concat_mirrored_trajectories()

        self._compute_object_motion_start()

        self.object_name = str(data["object_names"][0])
        surface_path = object_assets_dir / self.object_name / "surface.npy"
        self.surface = torch.tensor(np.load(surface_path), dtype=torch.float32, device=device)

    def __repr__(self) -> str:
        num_frames = int(self.joint_pos.shape[0])
        clip_len_min = int(self.clip_lengths.min().item())
        clip_len_max = int(self.clip_lengths.max().item())
        clip_len_mean = float(self.clip_lengths.float().mean().item())
        return (
            f"{self.__class__.__name__}("
            f"path={self.motion_path.name!r}, "
            f"object={self.object_name!r}, "
            f"fps={self.fps}, "
            f"num_clips={self.num_clips}, "
            f"num_frames={num_frames}, "
            f"clip_len=[{clip_len_min}, {clip_len_max}] (mean={clip_len_mean:.1f}), "
            f"num_joints={len(self.joint_names)}, "
            f"num_bodies={len(self.body_names)}, "
            f"surface_pts={int(self.surface.shape[0])}, "
            f"symmetry_augmentation={self.symmetry_augmentation}, "
            f"device={self.joint_pos.device})"
        )

    def _concat_mirrored_trajectories(self) -> None:
        """Append left-right mirrored copies of all clips."""
        device = self.joint_pos.device
        proxy = _symmetry_proxy(
            self.joint_names,
            self.body_names,
            self.joint_symmetry_mapping,
            self.spatial_symmetry_mapping,
        )
        joint_tf = joint_space_symmetry(proxy, self.joint_names).to(device)
        pos_tf = cartesian_space_symmetry(proxy, self.body_names, sign=(1, -1, 1)).to(device)
        ang_tf = cartesian_space_symmetry(proxy, self.body_names, sign=(-1, 1, -1)).to(device)
        contact_tf = cartesian_space_symmetry(proxy, self.body_names, sign=(1,)).to(device)

        t = self.joint_pos.shape[0]
        n_bodies = len(self.body_names)
        body_perm = pos_tf.perm.view(n_bodies, 3)[:, 0] // 3
        pelvis_idx = self.body_names.index("pelvis")

        joint_pos_m = joint_tf(self.joint_pos)
        joint_vel_m = joint_tf(self.joint_vel)
        body_pos_m = pos_tf(self._body_pos_w.reshape(t, -1)).reshape(t, n_bodies, 3)
        body_lin_vel_m = pos_tf(self._body_lin_vel_w.reshape(t, -1)).reshape(t, n_bodies, 3)
        body_ang_vel_m = ang_tf(self._body_ang_vel_w.reshape(t, -1)).reshape(t, n_bodies, 3)
        body_quat_m = _reflect_quat_w(self._body_quat_w)[:, body_perm]

        # Mirror object relative to the pelvis, then attach to the mirrored pelvis.
        anchor_pos = self._body_pos_w[:, pelvis_idx]
        anchor_quat = self._body_quat_w[:, pelvis_idx]
        anchor_pos_m = body_pos_m[:, pelvis_idx]
        anchor_quat_m = body_quat_m[:, pelvis_idx]
        object_pos_m, object_quat_m = _mirror_pose_in_anchor_frame(
            anchor_pos,
            anchor_quat,
            anchor_pos_m,
            anchor_quat_m,
            self.object_pos_w,
            self.object_quat_w,
            object_up_axis=self.object_up_axis,
        )
        object_lin_vel_m = _mirror_vec_in_anchor_frame(
            anchor_quat, anchor_quat_m, self.object_lin_vel_w, (1.0, -1.0, 1.0)
        )
        object_ang_vel_m = _mirror_vec_in_anchor_frame(
            anchor_quat, anchor_quat_m, self.object_ang_vel_w, (-1.0, 1.0, -1.0)
        )
        contact_m = contact_tf(self.contact_label)

        self.joint_pos = torch.cat([self.joint_pos, joint_pos_m], dim=0)
        self.joint_vel = torch.cat([self.joint_vel, joint_vel_m], dim=0)
        self._body_pos_w = torch.cat([self._body_pos_w, body_pos_m], dim=0)
        self._body_quat_w = torch.cat([self._body_quat_w, body_quat_m], dim=0)
        self._body_lin_vel_w = torch.cat([self._body_lin_vel_w, body_lin_vel_m], dim=0)
        self._body_ang_vel_w = torch.cat([self._body_ang_vel_w, body_ang_vel_m], dim=0)
        self.object_pos_w = torch.cat([self.object_pos_w, object_pos_m], dim=0)
        self.object_quat_w = torch.cat([self.object_quat_w, object_quat_m], dim=0)
        self.object_lin_vel_w = torch.cat([self.object_lin_vel_w, object_lin_vel_m], dim=0)
        self.object_ang_vel_w = torch.cat([self.object_ang_vel_w, object_ang_vel_m], dim=0)
        self.contact_label = torch.cat([self.contact_label, contact_m], dim=0)

        self.clip_lengths = torch.cat([self.clip_lengths, self.clip_lengths], dim=0)
        self.num_clips = int(self.clip_lengths.numel())
        self.clip_starts = torch.cat(
            [
                torch.zeros(1, dtype=torch.long, device=device),
                self.clip_lengths.cumsum(dim=0),
            ]
        )

    def _compute_object_motion_start(self) -> None:
        speed_thres = 0.02
        self.object_speed = self.object_lin_vel_w.norm(dim=-1)
        self.object_motion_start_step = torch.zeros(
            self.num_clips, dtype=torch.long, device=self.object_speed.device
        )
        for clip_id in range(self.num_clips):
            start = int(self.clip_starts[clip_id].item())
            length = int(self.clip_lengths[clip_id].item())
            moving = self.object_speed[start : start + length] > speed_thres
            if moving.any():
                self.object_motion_start_step[clip_id] = moving.to(torch.long).argmax()
            # else: leave at 0 (object never exceeds threshold in this clip)

    def frame_indices(self, clip_ids: torch.Tensor, time_steps: torch.Tensor) -> torch.Tensor:
        return self.clip_starts[clip_ids] + time_steps

    def sample_clips(self, num_envs: int) -> torch.Tensor:
        return torch.randint(0, self.num_clips, (num_envs,), device=self.clip_lengths.device, dtype=torch.long)
