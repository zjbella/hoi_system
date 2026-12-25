from __future__ import annotations
# NOTE:
# `symmetry_transform()` methods in this module are defined to be directly
# compatible with `ppo_symaug`: each transform acts on the flattened last
# observation dimension and preserves the same block order as `compute()` /
# densified `fcompute()` (including any `.repeat(len(cmd.future_offsets))`
# layout).

import torch
from tensordict import TensorDictBase
from typing_extensions import override

from active_adaptation.envs.mdp.observations.base import ObservationV2
from active_adaptation.utils.math import (
    matrix_from_quat,
    quat_conjugate,
    quat_mul,
    quat_rotate,
    quat_rotate_inverse,
)
from active_adaptation.utils.symmetry import (
    SymmetryTransform,
    cartesian_space_symmetry,
    joint_space_symmetry,
)
from hoi1.commands import HoiCommands
from hoi1.observation_recipes import (
    compute_future_anchor_ori_b,
    compute_future_anchor_pos_b,
    compute_future_body_ori_b,
    compute_future_body_pos_b,
    compute_future_obj_ori_b,
    compute_future_obj_pos_b,
)


def _pos_quat_to_frame_b(
    anchor_pos_w: torch.Tensor,
    anchor_quat_w: torch.Tensor,
    target_pos_w: torch.Tensor,
    target_quat_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    pos_b = quat_rotate_inverse(anchor_quat_w, target_pos_w - anchor_pos_w)
    quat_b = quat_mul(quat_conjugate(anchor_quat_w), target_quat_w)
    return pos_b, quat_b


# Row-major flatten of R[..., :, :2]. Under S R S, S=diag(1,-1,1),
# R[1,0] is negated and R[1,1] is unchanged. The object is Z-up.
ROT6_MIRROR = (1., -1., -1., 1., 1., -1.)


def _quat_to_6d(quat: torch.Tensor) -> torch.Tensor:
    return matrix_from_quat(quat)[..., :2].flatten(-2)


def _body_scalar_transform(asset, body_names: list[str]) -> SymmetryTransform:
    symmetry_mapping = asset.cfg.spatial_symmetry_mapping
    name_to_idx = {name: i for i, name in enumerate(body_names)}
    perm = [name_to_idx[symmetry_mapping[name]] for name in body_names]
    return SymmetryTransform(torch.tensor(perm), torch.ones(len(perm)))


def _body_ori_transform(asset, body_names: list[str]) -> SymmetryTransform:
    """Mirror transform for flattened two-column rotation features (6 dims/body)."""
    symmetry_mapping = asset.cfg.spatial_symmetry_mapping
    name_to_idx = {name: i for i, name in enumerate(body_names)}
    perm = []
    signs = []
    for name in body_names:
        j = name_to_idx[symmetry_mapping[name]]
        perm.extend([j * 6 + k for k in range(6)])
        signs.extend(ROT6_MIRROR)
    return SymmetryTransform(torch.tensor(perm), torch.tensor(signs))


def _fupdate_anchor_frame(td: TensorDictBase, cmd: HoiCommands) -> None:
    # Advances with time_steps / clip_ids — must be buffered for deferred fcompute.
    td["future_frame_idx"] = cmd._future_frame_idx
    td["anchor_pos_w"] = cmd.robot_anchor_pos_w
    td["anchor_quat_w"] = cmd.robot_anchor_quat_w
    td["episode_origin"] = cmd.env.episode_origin


class motion_future_joint_pos(ObservationV2[HoiCommands]):
    @override
    def compute(self) -> torch.Tensor:
        return self.command_manager.future_joint_pos.reshape(self.num_envs, -1)

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        cmd = self.command_manager
        return joint_space_symmetry(cmd.robot, cmd.robot.joint_names).repeat(
            len(cmd.future_offsets)
        )


class motion_future_joint_vel(ObservationV2[HoiCommands]):
    @override
    def compute(self) -> torch.Tensor:
        return self.command_manager.future_joint_vel.reshape(self.num_envs, -1)

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        cmd = self.command_manager
        return joint_space_symmetry(cmd.robot, cmd.robot.joint_names).repeat(
            len(cmd.future_offsets)
        )


class motion_contact_label(ObservationV2[HoiCommands]):
    @override
    def compute(self) -> torch.Tensor:
        return self.command_manager.ref_contact_label.reshape(self.num_envs, -1)

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        cmd = self.command_manager
        return _body_scalar_transform(cmd.robot, cmd.body_names)


class motion_future_contact_label(ObservationV2[HoiCommands]):
    @override
    def compute(self) -> torch.Tensor:
        return self.command_manager.future_contact_label.reshape(self.num_envs, -1)

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        cmd = self.command_manager
        return _body_scalar_transform(cmd.robot, cmd.body_names).repeat(
            len(cmd.future_offsets)
        )


class contact(ObservationV2[HoiCommands]):
    def __init__(self, sensor_name: str, hand_body_names:list[str], threshold: float = 1.0):
        super().__init__()
        self.sensor_name = sensor_name
        self.hand_body_names=hand_body_names
        self.threshold = float(threshold)

    @override
    def _initialize(self, env):
        super()._initialize(env)
        self.sensor = self.env.scene.sensors[self.sensor_name]
        self.hand_indices = self.command_manager.robot.find_bodies(
            self.hand_body_names,
            preserve_order=True,
        )[0]

    @override
    def compute(self) -> torch.Tensor:
        force_norm = self.sensor.data.net_forces_w[:, self.hand_indices].norm(dim=-1)
        return (force_norm > self.threshold).float()

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        cmd = self.command_manager
        return _body_scalar_transform(cmd.robot, self.hand_body_names)


class motion_future_anchor_pos_b(ObservationV2[HoiCommands]):
    def __init__(self, functional: bool = False):
        super().__init__(functional=functional)

    @override
    def compute(self) -> torch.Tensor:
        cmd = self.command_manager
        return compute_future_anchor_pos_b(
            cmd.motion,
            cmd._future_frame_idx,
            cmd.motion_anchor_index,
            cmd.env.episode_origin,
            cmd.robot_anchor_pos_w,
            cmd.robot_anchor_quat_w,
        )

    @override
    def fupdate(self, tensordict: TensorDictBase) -> None:
        _fupdate_anchor_frame(tensordict, self.command_manager)

    @override
    def fcompute(self, tensordict: TensorDictBase) -> torch.Tensor:
        cmd = self.command_manager
        return compute_future_anchor_pos_b(
            cmd.motion,
            tensordict["future_frame_idx"],
            cmd.motion_anchor_index,
            tensordict["episode_origin"],
            tensordict["anchor_pos_w"],
            tensordict["anchor_quat_w"],
        )

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        cmd = self.command_manager
        return SymmetryTransform(
            torch.arange(3), torch.tensor([1.0, -1.0, 1.0])
        ).repeat(len(cmd.future_offsets))


class motion_future_anchor_ori_b(ObservationV2[HoiCommands]):
    def __init__(self, functional: bool = False):
        super().__init__(functional=functional)

    @override
    def compute(self) -> torch.Tensor:
        cmd = self.command_manager
        return compute_future_anchor_ori_b(
            cmd.motion,
            cmd._future_frame_idx,
            cmd.motion_anchor_index,
            cmd.env.episode_origin,
            cmd.robot_anchor_pos_w,
            cmd.robot_anchor_quat_w,
        )

    @override
    def fupdate(self, tensordict: TensorDictBase) -> None:
        _fupdate_anchor_frame(tensordict, self.command_manager)

    @override
    def fcompute(self, tensordict: TensorDictBase) -> torch.Tensor:
        cmd = self.command_manager
        return compute_future_anchor_ori_b(
            cmd.motion,
            tensordict["future_frame_idx"],
            cmd.motion_anchor_index,
            tensordict["episode_origin"],
            tensordict["anchor_pos_w"],
            tensordict["anchor_quat_w"],
        )

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        cmd = self.command_manager
        return SymmetryTransform(
            torch.arange(6), torch.tensor(ROT6_MIRROR)
        ).repeat(len(cmd.future_offsets))


class motion_future_body_pos_b(ObservationV2[HoiCommands]):
    def __init__(self, relative: bool = False, functional: bool = False):
        super().__init__(functional=functional)
        self.relative = relative

    @override
    def compute(self) -> torch.Tensor:
        cmd = self.command_manager
        current_body_pos = None
        if self.relative:
            current_body_pos = cmd.robot_body_pos_w[:, cmd.body_indices]
        return compute_future_body_pos_b(
            cmd.motion,
            cmd._future_frame_idx,
            cmd.motion_body_indices,
            cmd.env.episode_origin,
            cmd.robot_anchor_pos_w,
            cmd.robot_anchor_quat_w,
            relative=self.relative,
            current_body_pos=current_body_pos,
        )

    @override
    def fupdate(self, tensordict: TensorDictBase) -> None:
        cmd = self.command_manager
        _fupdate_anchor_frame(tensordict, cmd)
        if self.relative:
            tensordict["current_body_pos"] = cmd.robot_body_pos_w[:, cmd.body_indices]

    @override
    def fcompute(self, tensordict: TensorDictBase) -> torch.Tensor:
        cmd = self.command_manager
        return compute_future_body_pos_b(
            cmd.motion,
            tensordict["future_frame_idx"],
            cmd.motion_body_indices,
            tensordict["episode_origin"],
            tensordict["anchor_pos_w"],
            tensordict["anchor_quat_w"],
            relative=self.relative,
            current_body_pos=tensordict.get("current_body_pos", None),
        )

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        cmd = self.command_manager
        return cartesian_space_symmetry(cmd.robot, cmd.body_names, sign=(1, -1, 1)).repeat(
            len(cmd.future_offsets)
        )


class motion_future_body_ori_b(ObservationV2[HoiCommands]):
    def __init__(self, functional: bool = False):
        super().__init__(functional=functional)

    @override
    def compute(self) -> torch.Tensor:
        cmd = self.command_manager
        return compute_future_body_ori_b(
            cmd.motion,
            cmd._future_frame_idx,
            cmd.motion_body_indices,
            cmd.env.episode_origin,
            cmd.robot_anchor_pos_w,
            cmd.robot_anchor_quat_w,
        )

    @override
    def fupdate(self, tensordict: TensorDictBase) -> None:
        _fupdate_anchor_frame(tensordict, self.command_manager)

    @override
    def fcompute(self, tensordict: TensorDictBase) -> torch.Tensor:
        cmd = self.command_manager
        return compute_future_body_ori_b(
            cmd.motion,
            tensordict["future_frame_idx"],
            cmd.motion_body_indices,
            tensordict["episode_origin"],
            tensordict["anchor_pos_w"],
            tensordict["anchor_quat_w"],
        )

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        cmd = self.command_manager
        return _body_ori_transform(cmd.robot, cmd.body_names).repeat(len(cmd.future_offsets))


class motion_future_obj_pos_b(ObservationV2[HoiCommands]):
    def __init__(self, functional: bool = False):
        super().__init__(functional=functional)

    @override
    def compute(self) -> torch.Tensor:
        cmd = self.command_manager
        return compute_future_obj_pos_b(
            cmd.motion,
            cmd._future_frame_idx,
            cmd.env.episode_origin,
            cmd.robot_anchor_pos_w,
            cmd.robot_anchor_quat_w,
        )

    @override
    def fupdate(self, tensordict: TensorDictBase) -> None:
        _fupdate_anchor_frame(tensordict, self.command_manager)

    @override
    def fcompute(self, tensordict: TensorDictBase) -> torch.Tensor:
        cmd = self.command_manager
        return compute_future_obj_pos_b(
            cmd.motion,
            tensordict["future_frame_idx"],
            tensordict["episode_origin"],
            tensordict["anchor_pos_w"],
            tensordict["anchor_quat_w"],
        )

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        cmd = self.command_manager
        return SymmetryTransform(
            torch.arange(3), torch.tensor([1.0, -1.0, 1.0])
        ).repeat(len(cmd.future_offsets))


class motion_future_obj_ori_b(ObservationV2[HoiCommands]):
    def __init__(self, functional: bool = False):
        super().__init__(functional=functional)

    @override
    def compute(self) -> torch.Tensor:
        cmd = self.command_manager
        return compute_future_obj_ori_b(
            cmd.motion,
            cmd._future_frame_idx,
            cmd.env.episode_origin,
            cmd.robot_anchor_pos_w,
            cmd.robot_anchor_quat_w,
        )

    @override
    def fupdate(self, tensordict: TensorDictBase) -> None:
        _fupdate_anchor_frame(tensordict, self.command_manager)

    @override
    def fcompute(self, tensordict: TensorDictBase) -> torch.Tensor:
        cmd = self.command_manager
        return compute_future_obj_ori_b(
            cmd.motion,
            tensordict["future_frame_idx"],
            tensordict["episode_origin"],
            tensordict["anchor_pos_w"],
            tensordict["anchor_quat_w"],
        )

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        cmd = self.command_manager
        return SymmetryTransform(
            torch.arange(6), torch.tensor(ROT6_MIRROR)
        ).repeat(len(cmd.future_offsets))


class goal_conditions_b(ObservationV2[HoiCommands]):
    @override
    def compute(self) -> torch.Tensor:
        cmd = self.command_manager
        if cmd.goal_target is None:
            raise RuntimeError("Goal target is unavailable before the first command reset")
        target = cmd.goal_target
        terminal_pos_b, terminal_quat_b = _pos_quat_to_frame_b(
            cmd.robot_anchor_pos_w, cmd.robot_anchor_quat_w,
            target.object_pos_w, target.object_quat_w,
        )
        root_pos_b, root_quat_b = _pos_quat_to_frame_b(
            cmd.robot_anchor_pos_w, cmd.robot_anchor_quat_w,
            target.root_pos_w, target.root_quat_w,
        )
        object_initial_pos_b,object_initial_quat_b = _pos_quat_to_frame_b(
            cmd.robot_anchor_pos_w, cmd.robot_anchor_quat_w,
            target.object_initial_pos_w, target.object_initial_quat_w,
        )
        keep=1.0
        req=getattr(cmd,"hand_request",None)
        if getattr(req,"program",False) or hasattr(req,"clock"):
            keep=0.
            root_pos_b=torch.zeros_like(root_pos_b)
        if getattr(req,"rich",False):
            from .fidelity import progress
            keep=max(0.,1.-progress(req)*2)
            root_pos_b=root_pos_b*keep
        terminal = torch.cat(
            [
                terminal_pos_b,
                _quat_to_6d(terminal_quat_b),
                root_pos_b,
                _quat_to_6d(root_quat_b)*keep,
                object_initial_pos_b,
                _quat_to_6d(object_initial_quat_b),
                torch.zeros_like(target.contact) if hasattr(cmd, "hand_request") and not getattr(cmd.hand_request,"legacy",False) else target.contact,
            ],
            dim=-1,
        )
        return terminal.flatten(1)

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        cmd = self.command_manager
        body_names = cmd.motion.body_names
        body_to_index = {name: i for i, name in enumerate(body_names)}
        missing = [name for name in body_names if name not in cmd.motion.spatial_symmetry_mapping]
        if missing:
            raise ValueError(f"Goal contact symmetry mapping is missing bodies: {missing}")
        contact_perm = [
            body_to_index[cmd.motion.spatial_symmetry_mapping[name]]
            for name in body_names
        ]

        # Per condition: object pos(3), object rot6, anchor pos(3), anchor
        # rot6, all motion-body contact labels. This exactly matches compute.
        contact_start = 27
        perm = [0, 1, 2, *range(3, 9), 9, 10, 11, *range(12, 18),18,19,20,*range(21,27)]
        perm.extend(contact_start + index for index in contact_perm)
        signs = [
            1.0, -1.0, 1.0,
            *ROT6_MIRROR,
            1.0, -1.0, 1.0,
            *ROT6_MIRROR,
            1.0, -1.0, 1.0,
            *ROT6_MIRROR,
            *([1.0] * len(body_names)),
        ]
        return SymmetryTransform(torch.tensor(perm), torch.tensor(signs))


class robot_body_pos_b(ObservationV2[HoiCommands]):
    @override
    def compute(self) -> torch.Tensor:
        cmd = self.command_manager
        bi = cmd.body_indices
        pos_w = cmd.robot_body_pos_w[:, bi]
        quat_w = cmd.robot_body_quat_w[:, bi]
        n_bodies = pos_w.shape[1]
        anchor_pos = cmd.robot_anchor_pos_w[:, None, :].expand(-1, n_bodies, -1)
        anchor_quat = cmd.robot_anchor_quat_w[:, None, :].expand(-1, n_bodies, -1)
        pos_b, _ = _pos_quat_to_frame_b(anchor_pos, anchor_quat, pos_w, quat_w)
        return pos_b.reshape(self.num_envs, -1)

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        cmd = self.command_manager
        return cartesian_space_symmetry(cmd.robot, cmd.body_names, sign=(1, -1, 1))


class robot_body_ori_b(ObservationV2[HoiCommands]):
    @override
    def compute(self) -> torch.Tensor:
        cmd = self.command_manager
        bi = cmd.body_indices
        pos_w = cmd.robot_body_pos_w[:, bi]
        quat_w = cmd.robot_body_quat_w[:, bi]
        n_bodies = pos_w.shape[1]
        anchor_pos = cmd.robot_anchor_pos_w[:, None, :].expand(-1, n_bodies, -1)
        anchor_quat = cmd.robot_anchor_quat_w[:, None, :].expand(-1, n_bodies, -1)
        _, quat_b = _pos_quat_to_frame_b(anchor_pos, anchor_quat, pos_w, quat_w)
        mat = matrix_from_quat(quat_b)
        return mat[..., :2].reshape(self.num_envs, -1)

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        cmd = self.command_manager
        return _body_ori_transform(cmd.robot, cmd.body_names)


class object_pos_b(ObservationV2[HoiCommands]):
    @override
    def compute(self) -> torch.Tensor:
        cmd = self.command_manager
        pos_b, _ = _pos_quat_to_frame_b(
            cmd.robot_anchor_pos_w,
            cmd.robot_anchor_quat_w,
            cmd.obj_pos_w,
            cmd.obj_quat_w,
        )
        return pos_b.reshape(self.num_envs, -1)

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        return SymmetryTransform(torch.arange(3), torch.tensor([1.0, -1.0, 1.0]))


class object_rot_b(ObservationV2[HoiCommands]):
    @override
    def compute(self) -> torch.Tensor:
        cmd = self.command_manager
        _, quat_b = _pos_quat_to_frame_b(
            cmd.robot_anchor_pos_w,
            cmd.robot_anchor_quat_w,
            cmd.obj_pos_w,
            cmd.obj_quat_w,
        )
        mat = matrix_from_quat(quat_b)
        return mat[..., :2].reshape(self.num_envs, -1)

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        return SymmetryTransform(
            torch.arange(6), torch.tensor(ROT6_MIRROR)
        )


class object_nearest_point_b(ObservationV2[HoiCommands]):
    """Per-body vector from each robot body to its nearest point on the object surface,
    expressed in the robot anchor frame. (num_envs, num_bodies * 3)
    """
    @override
    def compute(self) -> torch.Tensor:
        cmd = self.command_manager
        body_pos_w = cmd.robot_body_pos_w
        n_bodies = body_pos_w.shape[1]

        surface_obj = cmd.motion.surface.unsqueeze(0).expand(self.num_envs, -1, -1)
        surface_w = quat_rotate(cmd.obj_quat_w[:, None, :], surface_obj) + cmd.obj_pos_w[:, None, :]
        dist = torch.cdist(body_pos_w, surface_w)
        nearest_idx = dist.argmin(dim=-1)
        nearest_w = surface_w.gather(1, nearest_idx.unsqueeze(-1).expand(-1, -1, 3))
        diff_w = nearest_w - body_pos_w
        diff_b = quat_rotate_inverse(
            cmd.robot_anchor_quat_w[:, None, :].expand(-1, n_bodies, -1),
            diff_w,
        )
        return diff_b.reshape(self.num_envs, -1)

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        cmd = self.command_manager
        return cartesian_space_symmetry(cmd.robot, cmd.robot.body_names, sign=(1, -1, 1))


class object_point_cloud_b(ObservationV2[HoiCommands]):
    @override
    def compute(self) -> torch.Tensor:
        cmd = self.command_manager
        surface_obj = cmd.motion.surface.unsqueeze(0).expand(self.num_envs, -1, -1)
        surface_w = quat_rotate(cmd.obj_quat_w[:, None, :], surface_obj) + cmd.obj_pos_w[:, None, :]
        surface_b = quat_rotate_inverse(
            cmd.robot_anchor_quat_w[:, None, :].expand(-1, surface_w.shape[1], -1),
            surface_w - cmd.robot_anchor_pos_w[:, None, :],
        )
        return surface_b.reshape(self.num_envs, -1)

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        n_points = self.command_manager.motion.surface.shape[0]
        return SymmetryTransform(
            torch.arange(n_points * 3),
            torch.tensor([1.0, -1.0, 1.0]).repeat(n_points),
        )

class object_goal_progress(ObservationV2["HoiCommands"]):
    @override
    def compute(self):
        cmd = self.command_manager
        target = cmd.goal_target

        initial_pos = target.object_initial_pos_w
        target_pos = target.object_pos_w
        current_pos = cmd.obj_pos_w

        # Planar distance (XY), suitable for tabletop object manipulation.
        initial_dist = torch.linalg.vector_norm(
            target_pos[..., :2] - initial_pos[..., :2],
            dim=-1,
            keepdim=True,
        )
        current_dist = torch.linalg.vector_norm(
            target_pos[..., :2] - current_pos[..., :2],
            dim=-1,
            keepdim=True,
        )

        progress = 1.0 - current_dist / initial_dist.clamp_min(1e-6)
        return progress

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        return SymmetryTransform(torch.arange(1), torch.tensor([1.0]))


class target_pos_b(ObservationV2[HoiCommands]):
    @override
    def compute(self) -> torch.Tensor:
        cmd = self.command_manager
        pos_b, _ = _pos_quat_to_frame_b(
            cmd.robot_anchor_pos_w,
            cmd.robot_anchor_quat_w,
            cmd.goal_target.object_pos_w,
            cmd.goal_target.object_quat_w,
        )
        return pos_b.reshape(self.num_envs, -1)

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        return SymmetryTransform(torch.arange(3), torch.tensor([1.0, -1.0, 1.0]))


class target_rot_b(ObservationV2[HoiCommands]):
    @override
    def compute(self) -> torch.Tensor:
        cmd = self.command_manager
        _, quat_b = _pos_quat_to_frame_b(
            cmd.robot_anchor_pos_w,
            cmd.robot_anchor_quat_w,
            cmd.goal_target.object_pos_w,
            cmd.goal_target.object_quat_w,
        )
        mat = matrix_from_quat(quat_b)
        return mat[..., :2].reshape(self.num_envs, -1)

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        return SymmetryTransform(
            torch.arange(6), torch.tensor(ROT6_MIRROR)
        )
    
from hoi1.commands.generated_bank import GeneratedMotionBank
from hoi1.commands.data import _resolve_motion_path

class generated_contact_b(ObservationV2[HoiCommands]):
    def __init__(self, bank_path: str, cross_probability=0., approach_radius=0.9, blend_distance=0.3):
        super().__init__()
        if not 0 <= cross_probability <= 1 or not 0 < blend_distance <= approach_radius:
            raise ValueError("Invalid contact fusion probability or distances")
        self.cross_probability = cross_probability
        self.approach_radius = approach_radius
        self.blend_distance = blend_distance
        self.bank_path = _resolve_motion_path(bank_path)

    @override
    def _initialize(self, env):
        super()._initialize(env)

        cmd = self.command_manager

        self.bank = GeneratedMotionBank(
            self.bank_path,
            cmd.motion,
            self.device,
        )

        self.body_ids, self.body_names = cmd.robot.find_bodies(
            self.bank.body_names,
            preserve_order=True,
        )
        self.body_ids = torch.as_tensor(
            self.body_ids, dtype=torch.long, device=self.device
        )

        if self.body_names != self.bank.body_names:
            raise ValueError(
                "Generated body order differs from robot body order."
            )

        # Map generated joint order to robot joint order.
        if set(self.bank.joint_names) != set(cmd.robot.joint_names):
            raise ValueError(
                "Generated joint names do not match robot joint names."
            )

        self.joint_ids = torch.as_tensor(
            [
                self.bank.joint_names.index(name)
                for name in cmd.robot.joint_names
            ],
            dtype=torch.long,
            device=self.device,
        )

        # Map contact bodies to the generated body ordering.
        self.contact_ids = torch.as_tensor(
            [
                self.bank.body_names.index(name)
                for name in self.bank.contact_body_names
            ],
            dtype=torch.long,
            device=self.device,
        )

        if self.bank.contact_mask.shape[1] != len(self.bank.contact_body_names):
            raise ValueError(
                "Contact mask dimension does not match contact body names."
            )

        if self.cross_probability:
            import numpy as np
            with np.load(self.bank_path) as archive:
                families = [str(n).rsplit("_v", 1)[0] for n in archive["motion_names"]]
            n = len(families)
            rows = []
            for row in range(len(self.bank.contact_mask)):
                candidates = [j + row // n * n for j in range(n) if families[j] != families[row % n]]
                rows.append(candidates)
            width = max(1, max(map(len, rows)))
            self.donor_counts = torch.tensor([len(row) for row in rows], device=self.device)
            self.donors = torch.tensor([row + [i] * (width - len(row)) for i, row in enumerate(rows)], device=self.device)
            self.finger_joints = [j for j, name in enumerate(cmd.robot.joint_names) if name.startswith(("L_", "R_"))]
            self.blend = torch.zeros(self.num_envs, device=self.device)
            self.draw = torch.rand(self.num_envs, 2, device=self.device)
            cmd.contact_fusion = self

    def reset(self, env_ids, tensordict):
        if self.cross_probability:
            self.blend[env_ids] = 0
            self.draw[env_ids] = torch.rand(len(env_ids), 2, device=self.device)

    def contact_waypoint(self, host):
        cmd = self.command_manager
        distance = (cmd.robot_anchor_pos_w[:, :2] - cmd.obj_pos_w[:, :2]).norm(dim=-1)
        proximity = ((self.approach_radius - distance) / self.blend_distance).clamp(0, 1)
        self.blend.copy_(torch.maximum(self.blend, proximity))
        count = self.donor_counts[host]
        slot = (self.draw[:, 1] * count).long()
        donor = self.donors[host, slot]
        weight = self.blend * (self.draw[:, 0] < self.cross_probability) * (count > 0)
        endpoint = self.bank.get_terminal
        source = endpoint("body_pos_w_seq", donor)[:, self.contact_ids]
        offset = source - endpoint("object_pos_w_seq", donor)[:, None]
        donor_q = endpoint("object_quat_w_seq", donor)[:, None].expand(-1, offset.shape[1], -1)
        local = quat_rotate_inverse(donor_q, offset)
        host_q = endpoint("object_quat_w_seq", host)[:, None].expand_as(donor_q)
        aligned = quat_rotate(host_q, local) + endpoint("object_pos_w_seq", host)[:, None]
        return donor, weight, aligned

    @override
    def compute(self) -> torch.Tensor:
        cmd = self.command_manager
        sample_ids = self.bank.sample_for_reference(cmd.clip_ids)
        legacy=getattr(self,"legacy",False)
        if legacy:
            host=sample_ids
            sample_ids=self.choice%self.total

        # Terminal generated intermediate goal.
        joint_pos = self.bank.get_terminal("joint_pos_seq", sample_ids)
        root_pos = self.bank.get_terminal("root_pos_w_seq", sample_ids)
        root_quat = self.bank.get_terminal("root_quat_w_seq", sample_ids)
        object_pos = self.bank.get_terminal("object_pos_w_seq", sample_ids)
        object_quat = self.bank.get_terminal("object_quat_w_seq", sample_ids)
        body_pos = self.bank.get_terminal("body_pos_w_seq", sample_ids)

        if legacy:
            # Rigid donor transform in the same table axes as the sparse command.
            hpos=self.bank.get_terminal("object_pos_w_seq",host)
            hquat=self.bank.get_terminal("object_quat_w_seq",host)
            theta=(self.choice//self.total)*(.25*torch.pi)
            zero=torch.zeros_like(theta)
            rot=quat_mul(quat_mul(hquat,torch.stack([theta.cos(),zero,zero,theta.sin()],1)),quat_conjugate(object_quat))
            root_pos=hpos+quat_rotate(rot,root_pos-object_pos)
            root_quat=quat_mul(rot,root_quat)
            body_pos=hpos[:,None]+quat_rotate(rot[:,None].expand(-1,body_pos.shape[1],-1),body_pos-object_pos[:,None])
            object_pos,object_quat=hpos,hquat
        # Convert generated joint order to robot joint order.
        joint_pos = joint_pos[:, self.joint_ids]

        origin = cmd.env.episode_origin

        # Root and object targets in robot anchor frame.
        root_pos_b, root_quat_b = _pos_quat_to_frame_b(
            cmd.robot_anchor_pos_w,
            cmd.robot_anchor_quat_w,
            root_pos + origin,
            root_quat,
        )

        object_pos_b, object_quat_b = _pos_quat_to_frame_b(
            cmd.robot_anchor_pos_w,
            cmd.robot_anchor_quat_w,
            object_pos + origin,
            object_quat,
        )

        # All generated body positions in robot anchor frame.
        n_bodies = body_pos.shape[1]
        anchor_pos = cmd.robot_anchor_pos_w[:, None, :].expand(
            -1, n_bodies, -1
        )
        anchor_quat = cmd.robot_anchor_quat_w[:, None, :].expand(
            -1, n_bodies, -1
        )

        body_pos_b = quat_rotate_inverse(
            anchor_quat,
            body_pos + origin[:, None, :] - anchor_pos,
        )

        # Contact pattern at the terminal frame.
        contact_mask = self.bank.contact_mask[sample_ids].to(
            dtype=joint_pos.dtype
        )

        if self.cross_probability:
            donor, weight, aligned = self.contact_waypoint(sample_ids)
            finger = self.finger_joints
            donor_joints = self.bank.get_terminal("joint_pos_seq", donor)[:, self.joint_ids[finger]]
            joint_pos[:, finger] = torch.lerp(joint_pos[:, finger], donor_joints, weight[:, None])
            target = quat_rotate_inverse(anchor_quat[:, self.contact_ids], aligned + origin[:, None] - anchor_pos[:, self.contact_ids])
            body_pos_b[:, self.contact_ids] = torch.lerp(body_pos_b[:, self.contact_ids], target, weight[:, None, None])
            contact_mask = torch.lerp(contact_mask, self.bank.contact_mask[donor].to(contact_mask), weight[:, None])

        features = [
            joint_pos,
            root_pos_b,
            _quat_to_6d(root_quat_b),
            object_pos_b,
            _quat_to_6d(object_quat_b),
            body_pos_b.flatten(1),
            contact_mask,
        ]

        return torch.cat(features, dim=-1)

    @override
    def symmetry_transform(self) -> SymmetryTransform:
        cmd = self.command_manager
        device = self.device

        joint_transform = joint_space_symmetry(
            cmd.robot, cmd.robot.joint_names
        ).to(device)

        body_transform = cartesian_space_symmetry(
            cmd.robot, self.body_names, sign=(1, -1, 1)
        ).to(device)

        contact_transform = _body_scalar_transform(
            cmd.robot,
            self.bank.contact_body_names,
        ).to(device)

        def make_transform(signs):
            signs = torch.tensor(signs, dtype=torch.float32, device=device)
            return SymmetryTransform(
                torch.arange(len(signs), dtype=torch.long, device=device),
                signs,
            )

        transforms = [
            joint_transform,
            make_transform([1., -1., 1.]),
            make_transform(ROT6_MIRROR),
            make_transform([1., -1., 1.]),
            make_transform(ROT6_MIRROR),
            body_transform,
            contact_transform,
        ]

        perms = []
        signs = []
        offset = 0

        for transform in transforms:
            perms.append(transform.perm + offset)
            signs.append(transform.signs)
            offset += transform.perm.numel()

        return SymmetryTransform(
            torch.cat(perms, dim=0),
            torch.cat(signs, dim=0),
        )