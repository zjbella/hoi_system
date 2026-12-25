# MIT License
# 
# Copyright (c) 2023 Botian Xu, Tsinghua University
# 
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# 
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# 
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
import torch.utils._pytree as pytree

from torchrl.data import Composite, TensorSpec
from torchrl.modules import ProbabilisticActor
from tensordict import TensorDict
from tensordict.nn import (
    TensorDictModuleBase,
    TensorDictModule as Mod,
    TensorDictSequential as Seq,
)

from hydra.core.config_store import ConfigStore
from dataclasses import dataclass
from typing import Union, Tuple, Optional, TYPE_CHECKING
from collections import OrderedDict

if TYPE_CHECKING:
    from active_adaptation.envs.env_base import _EnvBase

from active_adaptation.learning.modules import (
    VecNorm,
    IndependentNormal,
    MLP,
)
from active_adaptation.learning.ppo.common import (
    ppo_clipped_loss,
    spo_loss,
    OBS_KEY,
    ACTION_KEY,
    REWARD_KEY,
    TERM_KEY,
    DONE_KEY,
    GAE,
    make_batch,
    Actor,
    Critic,
    hard_copy_
)
from active_adaptation.learning.utils.opt import MuonAdamWWrapper
from active_adaptation.learning.utils.distributed import check_parameters
from active_adaptation.learning.utils.dormancy import DormancyTracker
from active_adaptation.utils.profiling import ScopedTimer
from active_adaptation.utils.symmetry import SymmetryTransform

import active_adaptation as aa
import torch.distributed as distr
from torch.nn.parallel import DistributedDataParallel as DDP


REFERENCE_KEY = "reference"
EXTERO_KEY = "extero"

@dataclass
class PPOConfig:
    _target_: str = f"{__package__}.ppo_symaug.PPOPolicy"
    name: str = "ppo_symaug"
    train_every: int = 32
    ppo_epochs: int = 4
    num_minibatches: int = 4
    lr: float = 5e-4
    max_grad_norm: float = 1.0
    clip_param: float = 0.2
    entropy_coef: float = 0.002

    clamp_reward: bool = False

    activation: str = "Mish"
    spo: bool = False # use Simple Policy Optimization Loss
    muon: bool = True # use Muon optimizer
    symaug: bool = True
    
    compile: bool = False
    use_ddp: bool = True
    debug: bool = False # enable correctness checkers

    stage: str = "teacher"
    fusion: str = "concat"
    feature_dim: int = 256
    # Light upgrade over original (16,32,64)x1 (~0.04M): same width, 2 blocks/stage (~0.09M).
    visual_channels: Tuple[int, ...] = (16, 32, 64)
    visual_blocks_per_stage: int = 2  # conv+act blocks per downsample stage
    visual_mlp_hidden: int = 0  # 0 disables extra MLP before feature_dim
    # Distill losses (student1/2 adapt). 
    student_feature_coef: float = 1.0
    student_cosine_coef: float = 1.0
    student_actor_feature_coef: float = 1.0  # align fused _actor_feature via teacher fusion
    student_action_coef: float = 0.5  # align teacher action mean
    # Appearance aug on normalized RGB extero during adapt (closed-loop OOD robustness)
    extero_aug: bool = True
    extero_aug_prob: float = 0.8
    extero_aug_brightness: float = 0.25
    extero_aug_contrast: float = 0.25
    extero_aug_channel_scale: float = 0.2
    extero_aug_noise_std: float = 0.05
    # Depth sanitize / aug (used when extero C==1); range is owned by the policy.
    # VisualMimic: far=2.0, then fixed (d-near)/(far-near)-0.5 → [-0.5, 0.5] (no VecNorm).
    depth_near: float = 0.1
    depth_far: float = 2.0
    depth_noise_std: float = 0.02  # additive Gaussian noise [m]
    depth_noise_std_rel: float = 0.01  # multiplicative ~ N(0, rel) * depth
    depth_scale_range: float = 0.05  # per-sample global scale ±range
    depth_dropout_prob: float = 0.02  # random pixels → far (missing returns)
    save_depth_input_grid: bool = False
    # If true, copy teacher fusion/head into student at stage start / student1 eval
    # (needed for student1 and cold-start student2). Set false when continuing student2.
    seed_student_from_teacher: bool = True
    # student2: scale on visual_encoder grads during PPO (0 = freeze CNN in PPO;
    # distill still updates it via opt_adapt). ~0.1 = light RL finetune of vision.
    student_ppo_visual_lr_scale: float = 0.1
    in_keys: Tuple[str, ...] = ("reference", OBS_KEY)

# Because a student with a randomly initialized extero encoder may visit regions where the teacher
# is unable to provide good supervision, we adopt a three-stage training procedure:
cs = ConfigStore.instance()
# teacher: train the teacher policy with reference motion
cs.store("hoi.ppo_teacher", node=PPOConfig(stage="teacher", in_keys=("reference", OBS_KEY)), group="algo")
# student1: collect data using teacher policy, only distill features
cs.store("hoi.ppo_student1", node=PPOConfig(stage="student1", symaug=False, in_keys=("reference", OBS_KEY, "extero")), group="algo")
# student2: collect data using student policy (DAgger), distill features while running RL
cs.store("hoi.ppo_student2", node=PPOConfig(stage="student2", symaug=False, in_keys=("reference", OBS_KEY, "extero")), group="algo")


def vecnorm_sync_(module: nn.Module):
    if isinstance(module, VecNorm):
        module.synchronize(mode="broadcast")


class DepthNormalize(nn.Module):
    """VisualMimic-style depth prep for the encoder.

    Clamp meters to ``[near, far]``, map linearly to ``[0, 1]``, then center to
    ``[-0.5, 0.5]``. Fixed affine — no running VecNorm on depth.
    """

    def __init__(self, near: float, far: float):
        super().__init__()
        if not (0.0 <= near < far):
            raise ValueError(f"Need 0 <= depth_near < depth_far, got near={near}, far={far}")
        self.near = float(near)
        self.far = float(far)
        self.scale = self.far - self.near
        self._debug_save_dir = None
        self._debug_save_step = 0

    def enable_debug_save(self, output_dir) -> None:
        from pathlib import Path

        self._debug_save_dir = Path(output_dir)
        self._debug_save_dir.mkdir(parents=True, exist_ok=True)
        self._debug_save_step = 0

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        depth = depth.float()
        depth = torch.nan_to_num(
            depth, nan=self.far, posinf=self.far, neginf=self.near
        )
        depth = depth.clamp(self.near, self.far)
        depth_input = (depth - self.near) / self.scale - 0.5
        if self._debug_save_dir is not None and self._debug_save_step < 100:
            from torchvision.utils import make_grid, save_image

            images = (depth_input[:16].detach().float().cpu() + 0.5).clamp(0.0, 1.0)
            grid = make_grid(images, nrow=4)
            save_image(
                grid,
                self._debug_save_dir / f"depth_input_{self._debug_save_step:04d}.png",
            )
            self._debug_save_step += 1
        return depth_input


class VisualEncoder(nn.Module):
    """Resolution-agnostic image encoder for RGB or depth observations.

    Each stage downsamples with stride-2 conv, then applies extra stride-1 blocks
    for capacity. A small MLP head maps pooled features to ``feature_dim``.
    """

    def __init__(
        self,
        input_shape: torch.Size,
        feature_dim: int,
        channels: Tuple[int, ...],
        activation: type[nn.Module],
        blocks_per_stage: int = 2,
        mlp_hidden: int = 512,
    ):
        super().__init__()
        if len(input_shape) != 3:
            raise ValueError(f"Expected extero image shape (C, H, W), got {tuple(input_shape)}")
        if len(channels) == 0:
            raise ValueError("visual_channels must contain at least one channel size")
        if blocks_per_stage < 1:
            raise ValueError("visual_blocks_per_stage must be >= 1")

        in_channels = input_shape[0]
        layers: list[nn.Module] = []
        for out_channels in channels:
            layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(min(8, out_channels), out_channels),
                activation(),
            ])
            for _ in range(blocks_per_stage - 1):
                layers.extend([
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                    nn.GroupNorm(min(8, out_channels), out_channels),
                    activation(),
                ])
            in_channels = out_channels
        layers.extend([
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        ])
        if mlp_hidden and mlp_hidden > 0:
            layers.extend([
                nn.Linear(in_channels, mlp_hidden),
                nn.LayerNorm(mlp_hidden),
                activation(),
                nn.Linear(mlp_hidden, feature_dim),
            ])
        else:
            layers.append(nn.Linear(in_channels, feature_dim))
        layers.extend([
            nn.LayerNorm(feature_dim),
            activation(),
        ])
        self.net = nn.Sequential(*layers)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        batch_shape = image.shape[:-3]
        image = image.reshape(-1, *image.shape[-3:]).float()
        feature = self.net(image)
        return feature.reshape(*batch_shape, feature.shape[-1])


class DepthEncoder(nn.Module):
    """Depth-image encoder with two convolution blocks per stage."""
    def __init__(
        self,
        input_shape: torch.Size,
        feature_dim: int,
        channels: Tuple[int, ...],
        activation: type[nn.Module],
    ):
        super().__init__()

        if len(input_shape) != 3 or int(input_shape[0]) != 1:
            raise ValueError(
                f"Expected depth image shape (1, H, W), got {tuple(input_shape)}"
            )
        if not channels:
            raise ValueError(
                "visual_channels must contain at least one channel size"
            )

        in_channels = int(input_shape[0])
        layers: list[nn.Module] = []

        for out_channels in channels:
            # Downsample once per stage.
            layers.extend([
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                ),
                nn.GroupNorm(1, out_channels),
                activation(),

                # Increase capacity without further reducing resolution.
                nn.Conv2d(
                    out_channels,
                    out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                ),
                nn.GroupNorm(1, out_channels),
                activation(),
            ])
            in_channels = out_channels

        layers.extend([
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(in_channels, feature_dim),
            nn.LayerNorm(feature_dim),
            activation(),
        ])

        self.net = nn.Sequential(*layers)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        batch_shape = image.shape[:-3]
        image = image.reshape(-1, *image.shape[-3:]).float()
        feature = self.net(image)
        return feature.reshape(*batch_shape, feature.shape[-1])



class ConcatFusion(nn.Module):
    def __init__(self, feature_dim: int, activation: type[nn.Module]):
        super().__init__()
        self.net = MLP(
            [feature_dim * 2, feature_dim, feature_dim],
            activation=activation,
        )

    def forward(self, proprio: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([proprio, context], dim=-1))


class FiLMFusion(nn.Module):
    def __init__(self, feature_dim: int, activation: type[nn.Module]):
        super().__init__()
        self.context_proj = nn.Linear(feature_dim, feature_dim * 2)
        self.context_proj.weight._non_muon = True
        nn.init.zeros_(self.context_proj.weight)
        nn.init.zeros_(self.context_proj.bias)
        self.out = MLP(
            [feature_dim, feature_dim, feature_dim],
            activation=activation,
        )

    def forward(self, proprio: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        scale, shift = self.context_proj(context).chunk(2, dim=-1)
        return self.out(proprio * (1.0 + scale) + shift)


class CriticBackbone(nn.Module):
    def __init__(
        self,
        policy_dim: int,
        reference_dim: int,
        feature_dim: int,
        activation: type[nn.Module],
    ):
        super().__init__()
        self.policy_encoder = MLP([policy_dim, feature_dim, feature_dim], activation=activation, first_non_muon=True)
        self.reference_encoder = MLP([reference_dim, feature_dim, feature_dim], activation=activation, first_non_muon=True)
        self.fusion = ConcatFusion(feature_dim, activation)

    def forward(self, policy: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        policy_feature = self.policy_encoder(policy)
        reference_feature = self.reference_encoder(reference)
        return self.fusion(policy_feature, reference_feature)


class PPOPolicy(TensorDictModuleBase):
    """
    This policy is designed for teacher-student training where the teacher accepts reference motion
    while the student accepts images. We therefore have two encoder branches.
    """
    def __init__(
        self, 
        cfg: PPOConfig, 
        observation_spec: Composite, 
        action_spec: Composite, 
        reward_spec: TensorSpec,
        device,
        *,
        reference_transform: Optional[SymmetryTransform] = None,
        obs_transform: Optional[SymmetryTransform] = None,
        extero_transform: Optional[SymmetryTransform] = None,
        act_transform: Optional[SymmetryTransform] = None,
    ):
        super().__init__()
        self.cfg = cfg if isinstance(cfg, PPOConfig) else PPOConfig(**cfg)
        if self.cfg.debug and self.cfg.compile:
            raise ValueError("Debug mode and compile mode cannot be enabled together")
        if self.cfg.stage not in ("teacher", "student1", "student2"):
            raise ValueError(f"Invalid PPO stage: {self.cfg.stage}")
        if self.cfg.fusion not in ("concat", "film"):
            raise ValueError(f"Invalid PPO fusion: {self.cfg.fusion}")
        self.device = device

        self.entropy_coef = self.cfg.entropy_coef
        self.max_grad_norm = self.cfg.max_grad_norm
        self.clip_param = self.cfg.clip_param
        self.actor_loss_fn = spo_loss if self.cfg.spo else ppo_clipped_loss
        self.critic_loss_fn = nn.MSELoss(reduction="none")
        self.gae = GAE(0.99, 0.95)  

        fake_input = observation_spec.zero().to(self.device)
        spec_keys = set(observation_spec.keys(True, True))
        if REFERENCE_KEY not in spec_keys:
            raise ValueError(f"HOI PPO requires a `{REFERENCE_KEY}` observation group")
        if OBS_KEY not in spec_keys:
            raise ValueError(f"HOI PPO requires a `{OBS_KEY}` observation group")
        self.has_extero = EXTERO_KEY in spec_keys
        if self.cfg.stage in ("student1", "student2") and not self.has_extero:
            raise ValueError("Student stage requires an `extero` observation group")

        self.reference_transform = reference_transform.to(self.device) if reference_transform is not None else None
        self.obs_transform = obs_transform.to(self.device) if obs_transform is not None else None
        self.extero_transform = extero_transform.to(self.device) if extero_transform is not None else None
        self.act_transform = act_transform.to(self.device) if act_transform is not None else None

        policy_shape = observation_spec[OBS_KEY].shape
        reference_shape = observation_spec[REFERENCE_KEY].shape
        policy_dim = policy_shape[-1]
        reference_dim = reference_shape[-1]
        feature_dim = self.cfg.feature_dim

        vecnorm_modules = [
            Mod(VecNorm(policy_shape[-1:], decay=1.0), [OBS_KEY], ["_policy_normed"]),
            Mod(VecNorm(reference_shape[-1:], decay=1.0), [REFERENCE_KEY], ["_reference_normed"]),
        ]
        extero_shape = None
        self.extero_is_depth = False
        self.depth_normalizer = None
        if self.has_extero:
            extero_shape = observation_spec[EXTERO_KEY].shape[-3:]
            self.extero_is_depth = int(extero_shape[0]) == 1
            if self.extero_is_depth:
                # VisualMimic fixed affine → _extero_normed (skip running VecNorm on depth).
                self.depth_normalizer = DepthNormalize(
                    self.cfg.depth_near, self.cfg.depth_far
                )
                vecnorm_modules.append(
                    Mod(
                        self.depth_normalizer,
                        [EXTERO_KEY],
                        ["_extero_normed"],
                    )
                )
            else:
                vecnorm_modules.append(
                    Mod(VecNorm(extero_shape, (extero_shape[-3], 1, 1), decay=1.0), [EXTERO_KEY], ["_extero_normed"])
                )
        self.vecnorm = Seq(*vecnorm_modules).to(self.device)
        self.action_dim = action_spec.shape[-1]

        Activation = getattr(nn, self.cfg.activation)

        proprio_encoder = MLP(
            num_units=[policy_dim, feature_dim, feature_dim],
            activation=Activation,
            first_non_muon=True,
        )
        reference_encoder = MLP(
            num_units=[reference_dim, feature_dim, feature_dim],
            activation=Activation,
            first_non_muon=True,
        )
        visual_encoder = None
        if extero_shape is not None and len(extero_shape) == 3:
            if self.extero_is_depth:
                visual_encoder = DepthEncoder(
                    extero_shape,
                    feature_dim,
                    self.cfg.visual_channels,
                    Activation,
                )
            else:
                visual_encoder = VisualEncoder(
                    extero_shape,
                    feature_dim,
                    self.cfg.visual_channels,
                    Activation,
                    blocks_per_stage=self.cfg.visual_blocks_per_stage,
                    mlp_hidden=self.cfg.visual_mlp_hidden,
                )
        elif self.cfg.stage in ("student1", "student2"):
            raise ValueError(f"Student stage requires image-shaped extero observations, got {tuple(extero_shape)}")

        Fusion = ConcatFusion if self.cfg.fusion == "concat" else FiLMFusion
        teacher_fusion = Fusion(feature_dim, Activation)
        teacher_action_head = Actor(self.action_dim)
        self.actor_teacher: ProbabilisticActor = ProbabilisticActor(
            module=Seq(
                Mod(proprio_encoder, ["_policy_normed"], ["_policy_feature"]),
                Mod(reference_encoder, ["_reference_normed"], ["_reference_feature"]),
                Mod(teacher_fusion, ["_policy_feature", "_reference_feature"], ["_actor_feature"]),
                Mod(teacher_action_head, ["_actor_feature"], ["loc", "scale"])
            ),
            in_keys=["loc", "scale"],
            out_keys=[ACTION_KEY],
            distribution_class=IndependentNormal,
            return_log_prob=True
        ).to(self.device)
        self.proprio_encoder = proprio_encoder
        self.reference_encoder = reference_encoder
        self.teacher_fusion = teacher_fusion
        self.teacher_action_head = teacher_action_head

        if visual_encoder is not None:
            student_fusion = Fusion(feature_dim, Activation)
            student_action_head = Actor(self.action_dim)
            self.actor_student = ProbabilisticActor(
                module=Seq(
                    Mod(proprio_encoder, ["_policy_normed"], ["_policy_feature"]),
                    Mod(visual_encoder, ["_extero_normed"], ["_extero_feature"]),
                    Mod(student_fusion, ["_policy_feature", "_extero_feature"], ["_actor_feature"]),
                    Mod(student_action_head, ["_actor_feature"], ["loc", "scale"])
                ),
                in_keys=["loc", "scale"],
                out_keys=[ACTION_KEY],
                distribution_class=IndependentNormal,
                return_log_prob=True
            ).to(self.device)
            self.visual_encoder = visual_encoder
            self.student_fusion = student_fusion
            self.student_action_head = student_action_head
        else:
            self.actor_student = None
            self.student_fusion = None
        
        self.critic = Seq(
            Mod(
                CriticBackbone(policy_dim, reference_dim, feature_dim, Activation),
                ["_policy_normed", "_reference_normed"],
                ["_critic_feature"],
            ),
            Mod(Critic(1), ["_critic_feature"], ["state_value"])
        ).to(self.device)

        # the keys needed for `_update`
        self.training_keys = ["action_log_prob", "adv", "ret", "is_init", ACTION_KEY, OBS_KEY, REFERENCE_KEY]
        if self.has_extero:
            self.training_keys.append(EXTERO_KEY)

        self.vecnorm(fake_input)
        self.actor_teacher(fake_input)
        if self.actor_student is not None:
            self.actor_student(fake_input)
        self.critic(fake_input)

        def init_(module):
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, 0.1)
                nn.init.constant_(module.bias, 0.)
            elif isinstance(module, Actor):
                nn.init.orthogonal_(module.actor_mean.weight, 0.01)
                nn.init.constant_(module.actor_mean.bias, 0.)
        
        self.actor_teacher.apply(init_)
        if self.actor_student is not None:
            self.actor_student.apply(init_)
        self.critic.apply(init_)

        self._rollout_dormancy_tracker: Union[DormancyTracker, None] = None
        self.update = self._update
    
    @classmethod
    def from_env(cls, cfg: PPOConfig, env: _EnvBase, device: str):
        observation_spec = env.observation_spec
        action_spec = env.action_spec
        reward_spec = env.reward_spec
        if cfg.symaug:
            reference_transform = env.observation_groups[REFERENCE_KEY].symmetry_transform()
            obs_transform = env.observation_groups[OBS_KEY].symmetry_transform()
            if EXTERO_KEY in observation_spec.keys(True, True):
                extero_transform = env.observation_groups[EXTERO_KEY].symmetry_transform()
            else:
                extero_transform = None
        else:
            reference_transform = None
            obs_transform = None
            extero_transform = None
        act_transform = env.action_manager.symmetry_transform()
        policy = cls(
            cfg=cfg,
            observation_spec=observation_spec,
            action_spec=action_spec,
            reward_spec=reward_spec,
            device=device,
            reference_transform=reference_transform,
            obs_transform=obs_transform,
            extero_transform=extero_transform,
            act_transform=act_transform,
        )
        return policy

    @classmethod
    def from_state_dict(cls, state_dict: OrderedDict, device: str):
        pass
        return cls(...)

    def _seed_student_from_teacher(self, *, quiet: bool = False) -> None:
        """Copy teacher FiLM/concat fusion + action head into the student policy.

        proprio_encoder is already a shared module. visual_encoder is student-only
        (trained by distill). reference_encoder stays teacher-only.
        No-op when ``seed_student_from_teacher`` is false (e.g. student2 continue).
        """
        if not self.cfg.seed_student_from_teacher:
            return
        if self.student_fusion is None or self.student_action_head is None:
            return
        hard_copy_(self.teacher_fusion, self.student_fusion)
        hard_copy_(self.teacher_action_head, self.student_action_head)
        if not quiet:
            print("[Info]: Seeded student fusion + action_head from teacher.")

    def on_stage_start(self, stage: str, env: _EnvBase):
        # Since different stages have different observations,
        # we will need to run consecutive stages in different processes
        # Therefore, we do not switch phases in `train_ppo`
        if not stage in ("train", ""):
            return
        if self.cfg.stage in ("student1", "student2"):
            self.actor_teacher.requires_grad_(False)
            # Single seed point for training (after optional ckpt load in make_env_policy).
            self._seed_student_from_teacher()
        adapt_actor = self.actor_student
        if aa.is_distributed():
            if self.cfg.use_ddp:
                if self.cfg.stage == "teacher":
                    self.actor_teacher = DDP(
                        self.actor_teacher,
                        device_ids=[aa.get_local_rank()],
                        static_graph=True,
                    )
                elif adapt_actor is not None:
                    self.actor_student = DDP(
                        adapt_actor,
                        device_ids=[aa.get_local_rank()],
                        static_graph=True,
                    )
                self.critic = DDP(
                    self.critic,
                    device_ids=[aa.get_local_rank()],
                    static_graph=True,
                )
            else:
                for actor in (self.actor_teacher, self.actor_student):
                    if actor is None:
                        continue
                    for param in actor.parameters():
                        distr.broadcast(param, src=0)
                for param in self.critic.parameters():
                    distr.broadcast(param, src=0)
        self.should_reduce_grads = aa.is_distributed() and not self.cfg.use_ddp
        self.world_size = aa.get_world_size()

        if self.cfg.stage in ("teacher", "student2"):
            # teacher: full actor.
            # student2: fusion+action_head always; visual_encoder only if
            # student_ppo_visual_lr_scale > 0 (grads scaled down — full PPO on CNN
            # previously exploded approx_kl/clamp).
            if self.cfg.stage == "teacher":
                policy_modules: list[nn.Module] = [self.actor_teacher]
            else:
                policy_modules = [self.student_fusion, self.student_action_head]
                if self.cfg.student_ppo_visual_lr_scale > 0:
                    policy_modules = [self.visual_encoder, *policy_modules]
            self._ppo_policy_modules = policy_modules
            if self.cfg.muon:
                self.opt_policy = MuonAdamWWrapper(
                    [*policy_modules, self.critic],
                    lr=self.cfg.lr,
                    weight_decay=0.01
                )
            else:
                self.opt_policy = torch.optim.AdamW(
                    [
                        {"params": [p for m in policy_modules for p in m.parameters()]},
                        {"params": self.critic.parameters()},
                    ],
                    lr=self.cfg.lr,
                    weight_decay=0.01
                )
        else:
            self.opt_policy = None
            self._ppo_policy_modules = []

        if self.actor_student is not None:
            self.opt_adapt = torch.optim.AdamW(
                [{"params": self.visual_encoder.parameters()}],
                lr=self.cfg.lr,
                weight_decay=0.01,
            )
        else:
            self.opt_adapt = None

        self.update = self._update
        if self.cfg.compile and not aa.is_distributed():
            self.update = torch.compile(self.update)

    def get_rollout_policy(self, mode: str="train", critic: bool = False):
        if self._rollout_dormancy_tracker is not None:
            self._rollout_dormancy_tracker.close()
            self._rollout_dormancy_tracker = None

        # student1 trains the vision encoder via teacher rollouts; eval/deploy must
        # use actor_student so the distilled visual_encoder is actually exercised.
        # eval/play skip on_stage_start, so seed fusion/head here for student1.
        if self.cfg.stage == "teacher":
            actor = self.actor_teacher
        elif self.cfg.stage == "student1":
            if mode in ("eval", "deploy"):
                if self.actor_student is None:
                    raise RuntimeError("student1 eval/deploy requires actor_student")
                self._seed_student_from_teacher(quiet=True)
                actor = self.actor_student
            else:
                actor = self.actor_teacher
        elif self.cfg.stage == "student2":
            actor = self.actor_student
        else:
            raise ValueError(f"Invalid PPO stage: {self.cfg.stage}")

        if (
            mode == "eval"
            and self.cfg.save_depth_input_grid
            and self.depth_normalizer is not None
        ):
            from pathlib import Path

            output_dir = Path(aa.__file__).resolve().parents[1] / (
                "outputs_play/depth_policy_input"
            )
            self.depth_normalizer.enable_debug_save(output_dir)

        if critic:
            policy = Seq(self.vecnorm, actor, self.critic)
        else:
            policy = Seq(self.vecnorm, actor)

        if self.cfg.compile:
            policy = torch.compile(policy)
        if self.cfg.debug:
            tracker = DormancyTracker(policy)
            policy.forward = tracker.wrap(policy.forward)
            self._rollout_dormancy_tracker = tracker
        return policy

    @VecNorm.freeze()
    def train_op(self, tensordict: TensorDict):
        assert VecNorm.FROZEN, "VecNorm must be frozen before training"

        tensordict = tensordict.exclude("stats").to(self.device, non_blocking=True)

        self.vecnorm.to(self.device, non_blocking=True)
        self.actor_teacher.to(self.device)
        if self.actor_student is not None:
            self.actor_student.to(self.device)
        self.critic.to(self.device)

        if self.cfg.stage == "teacher":
            info = self.train_policy(tensordict)
        elif self.cfg.stage == "student1":
            info = self.train_adapt(tensordict)
        elif self.cfg.stage == "student2":
            info = {}
            # scale<=0: freeze CNN during PPO (distill-only vision).
            # scale>0: light PPO on vision (grads multiplied by scale in _update).
            freeze_visual = self.cfg.student_ppo_visual_lr_scale <= 0
            if freeze_visual:
                self.visual_encoder.requires_grad_(False)
            info.update(self.train_policy(tensordict))
            if freeze_visual:
                self.visual_encoder.requires_grad_(True)
            info.update(self.train_adapt(tensordict))
        return info

    def train_policy(self, tensordict: TensorDict):
        if self.cfg.stage == "teacher":
            actor = self.actor_teacher
        elif self.cfg.stage == "student2":
            actor = self.actor_student
        else:
            # we do not train policy in student1 stage
            raise ValueError(f"Invalid PPO stage: {self.cfg.stage}")
        infos = []

        with ScopedTimer("compute_advantage"):
            self.compute_advantage(tensordict, self.critic, "adv", "ret", self.cfg.clamp_reward)
            action = tensordict[ACTION_KEY]
            adv_unnormalized = tensordict["adv"]
            log_probs_before = tensordict["action_log_prob"]
            adv = tensordict["adv"]
            adv_mean = adv.mean()
            adv_std = adv.std()
            adv = (adv - adv_mean) / adv_std.clamp_min(1e-7)
            tensordict["adv"] = adv

        td = tensordict.select(*self.training_keys)
        for epoch in range(self.cfg.ppo_epochs):
            batch = make_batch(td, self.cfg.num_minibatches)
            for minibatch in batch:
                if self.cfg.symaug:
                    minibatch = self._augment_symmetry(minibatch)
                infos.append(self.update(minibatch, actor, symmetry_augmented=self.cfg.symaug))
        
        with torch.no_grad():
            tensordict_ = actor(self.vecnorm(tensordict.copy()))
            dist = IndependentNormal(tensordict_["loc"], tensordict_["scale"])
            log_probs_after = dist.log_prob(action)
            log_ratio = (log_probs_after - log_probs_before).reshape_as(adv_unnormalized)
            # log π_new/π_old · A: first-order signal of whether the post-update policy
            # shifts log-prob in the direction favored by the (unnormalized) advantage.
            policy_gain = log_ratio * adv_unnormalized
            # r(θ) · A with r = exp(log_ratio) = π_new/π_old; same weighted term as in
            # the unclipped PPO surrogate, useful to monitor IS-weighted advantage mass.
            weighted_ratio = log_ratio.exp() * adv_unnormalized
                
        infos = pytree.tree_map(lambda *xs: sum(xs).item() / len(xs), *infos)
        infos["actor/lr"] = self.opt_policy.param_groups[0]["lr"]
        infos["actor/policy_gain"] = policy_gain.mean().item()
        infos["actor/weighted_ratio"] = weighted_ratio.mean().item()
        infos["critic/value_mean"] = tensordict["ret"].mean().item()
        infos["critic/value_std"] = tensordict["ret"].std().item()
        infos["critic/value_max"] = tensordict["ret"].max().item()
        reward_aggregated = tensordict["next", "reward_aggregated"]
        infos["critic/neg_rew_ratio"] = (reward_aggregated <= 0.).float().mean().item()
        infos["critic/adv_mean"] = adv_mean.item()
        infos["critic/adv_std"] = adv_std.item()

        if self.cfg.debug and self._rollout_dormancy_tracker is not None:
            dormancy = self._rollout_dormancy_tracker.compute_dormancy()
            for module_name, value in dormancy.items():
                infos[f"dormancy/{module_name}"] = value
            self._rollout_dormancy_tracker.reset()
        
        if aa.is_distributed():
            self.vecnorm.apply(vecnorm_sync_)
            if self.cfg.debug:
                actor_diff = check_parameters(actor)
                critic_diff = check_parameters(self.critic)
                infos["actor/diff"] = actor_diff
                infos["critic/diff"] = critic_diff
        return dict(sorted(infos.items()))
    
    def train_adapt(self, tensordict: TensorDict):
        if self.opt_adapt is None:
            raise RuntimeError("train_adapt requires a student actor and adaptation optimizer")

        td = tensordict.select(OBS_KEY, REFERENCE_KEY, EXTERO_KEY, "is_init")
        infos = []
        for _ in range(self.cfg.ppo_epochs):
            batch = make_batch(td, self.cfg.num_minibatches)
            for minibatch in batch:
                if self.cfg.symaug:
                    minibatch = self._augment_adapt_symmetry(minibatch)
                infos.append(self._adapt_update(minibatch))

        infos = pytree.tree_map(lambda *xs: sum(xs).item() / len(xs), *infos)
        infos["adapt/lr"] = self.opt_adapt.param_groups[0]["lr"]

        if aa.is_distributed():
            self.vecnorm.apply(vecnorm_sync_)
        return dict(sorted(infos.items()))

    def _augment_adapt_symmetry(self, tensordict: TensorDict) -> TensorDict:
        symmetry = tensordict.empty()
        symmetry[REFERENCE_KEY] = self.reference_transform(tensordict[REFERENCE_KEY])
        symmetry[OBS_KEY] = self.obs_transform(tensordict[OBS_KEY])
        symmetry[EXTERO_KEY] = self.extero_transform(tensordict[EXTERO_KEY])
        symmetry["is_init"] = tensordict["is_init"]
        return torch.cat([tensordict, symmetry])

    def _augment_extero(self, image: torch.Tensor) -> torch.Tensor:
        """Cheap appearance noise on normalized RGB extero (N,C,H,W) or (...,C,H,W)."""
        if (not self.cfg.extero_aug) or (not self.training):
            return image
        if torch.rand((), device=image.device) > self.cfg.extero_aug_prob:
            return image

        x = image
        # Per-sample brightness / contrast (broadcast over spatial dims)
        leading = x.shape[:-3]
        # Flatten batch for simpler RNG shapes
        flat = x.reshape(-1, *x.shape[-3:])
        b = flat.shape[0]
        device, dtype = flat.device, flat.dtype

        if self.cfg.extero_aug_brightness > 0:
            bright = 1.0 + (torch.rand(b, 1, 1, 1, device=device, dtype=dtype) * 2 - 1) * self.cfg.extero_aug_brightness
            flat = flat * bright
        if self.cfg.extero_aug_contrast > 0:
            mean = flat.mean(dim=(-2, -1), keepdim=True)
            contrast = 1.0 + (torch.rand(b, 1, 1, 1, device=device, dtype=dtype) * 2 - 1) * self.cfg.extero_aug_contrast
            flat = (flat - mean) * contrast + mean
        if self.cfg.extero_aug_channel_scale > 0:
            c = flat.shape[1]
            scale = 1.0 + (torch.rand(b, c, 1, 1, device=device, dtype=dtype) * 2 - 1) * self.cfg.extero_aug_channel_scale
            flat = flat * scale
        if self.cfg.extero_aug_noise_std > 0:
            flat = flat + torch.randn_like(flat) * self.cfg.extero_aug_noise_std
        return flat.reshape(*leading, *x.shape[-3:])

    def _sanitize_depth_meters(self, depth: torch.Tensor) -> torch.Tensor:
        """Finite values only, clamped to ``[near, far]`` meters."""
        near, far = self.cfg.depth_near, self.cfg.depth_far
        depth = depth.float()
        depth = torch.nan_to_num(depth, nan=far, posinf=far, neginf=near)
        return depth.clamp(near, far)

    def _augment_depth(self, depth: torch.Tensor) -> torch.Tensor:
        """Sim2real-ish depth noise in meters (before fixed near/far normalize).

        Applies per-sample scale, additive + range-dependent Gaussian noise, and
        sparse dropouts filled with ``depth_far``. Always re-clamps afterward.
        """
        if (not self.cfg.extero_aug) or (not self.training):
            return depth
        if torch.rand((), device=depth.device) > self.cfg.extero_aug_prob:
            return depth

        leading = depth.shape[:-3]
        flat = depth.reshape(-1, *depth.shape[-3:]).float()
        b = flat.shape[0]
        device, dtype = flat.device, flat.dtype
        far = self.cfg.depth_far

        if self.cfg.depth_scale_range > 0:
            scale = 1.0 + (
                torch.rand(b, 1, 1, 1, device=device, dtype=dtype) * 2 - 1
            ) * self.cfg.depth_scale_range
            flat = flat * scale

        if self.cfg.depth_noise_std > 0:
            flat = flat + torch.randn_like(flat) * self.cfg.depth_noise_std

        if self.cfg.depth_noise_std_rel > 0:
            # Depth cameras often have noise that grows with range.
            flat = flat + flat * torch.randn_like(flat) * self.cfg.depth_noise_std_rel

        if self.cfg.depth_dropout_prob > 0:
            drop = torch.rand_like(flat) < self.cfg.depth_dropout_prob
            flat = flat.masked_fill(drop, far)

        flat = self._sanitize_depth_meters(flat)
        return flat.reshape(*leading, *depth.shape[-3:])

    def _extero_for_adapt(self, tensordict: TensorDict) -> torch.Tensor:
        """VecNorm policy/reference (+ depth fixed-norm or RGB aug) for distill."""
        if self.extero_is_depth:
            # Augment in meters, then vecnorm: policy/ref VecNorm + DepthNormalize.
            depth = self._sanitize_depth_meters(tensordict[EXTERO_KEY])
            depth = self._augment_depth(depth)
            tensordict.set(EXTERO_KEY, depth)
            self.vecnorm(tensordict)
            return tensordict["_extero_normed"]
        self.vecnorm(tensordict)
        return self._augment_extero(tensordict["_extero_normed"])

    @ScopedTimer("adapt_update")
    def _adapt_update(self, tensordict: TensorDict):
        valid = (~tensordict["is_init"]).float()
        valid_cnt = valid.sum().clamp_min(1.0)

        visual_encoder = self.visual_encoder
        extero = self._extero_for_adapt(tensordict)
        student_feature = visual_encoder(extero)

        with torch.no_grad():
            teacher_feature = self.reference_encoder(tensordict["_reference_normed"])
            policy_feature = self.proprio_encoder(tensordict["_policy_normed"])
            teacher_actor_feature = self.teacher_fusion(policy_feature, teacher_feature)
            teacher_loc, _ = self.teacher_action_head(teacher_actor_feature)

        # Student path uses student_fusion/head (same modules as rollout/PPO).
        # Teacher fusion/head are frozen targets only; adapt updates visual_encoder.
        student_actor_feature = self.student_fusion(policy_feature.detach(), student_feature)
        student_loc, _ = self.student_action_head(student_actor_feature)

        # Per-sample losses, masked by valid (non-reset) steps
        feature_mse = (student_feature - teacher_feature).square().mean(dim=-1, keepdim=True)
        feature_mse = (feature_mse.reshape_as(valid) * valid).sum() / valid_cnt

        cosine_loss = 1.0 - F.cosine_similarity(student_feature, teacher_feature, dim=-1)
        cosine_loss = (cosine_loss.unsqueeze(-1).reshape_as(valid) * valid).sum() / valid_cnt

        actor_feature_mse = (student_actor_feature - teacher_actor_feature).square().mean(dim=-1, keepdim=True)
        actor_feature_mse = (actor_feature_mse.reshape_as(valid) * valid).sum() / valid_cnt

        action_mse = (student_loc - teacher_loc).square().mean(dim=-1, keepdim=True)
        action_mse = (action_mse.reshape_as(valid) * valid).sum() / valid_cnt

        loss = (
            self.cfg.student_feature_coef * feature_mse
            + self.cfg.student_cosine_coef * cosine_loss
            + self.cfg.student_actor_feature_coef * actor_feature_mse
            + self.cfg.student_action_coef * action_mse
        )

        self.opt_adapt.zero_grad()
        loss.backward()

        # Adapt only steps visual_encoder; fusion/head are owned by PPO in student2.
        for mod in (self.student_fusion, self.student_action_head):
            if mod is not None:
                for param in mod.parameters():
                    param.grad = None

        if aa.is_distributed():
            for param in visual_encoder.parameters():
                if param.grad is None:
                    continue
                distr.all_reduce(param.grad, op=distr.ReduceOp.SUM)
                param.grad /= self.world_size

        grad_norm = nn.utils.clip_grad_norm_(visual_encoder.parameters(), self.max_grad_norm)
        self.opt_adapt.step()

        return {
            "adapt/feature_loss": feature_mse.detach(),
            "adapt/cosine_loss": cosine_loss.detach(),
            "adapt/actor_feature_loss": actor_feature_mse.detach(),
            "adapt/action_loss": action_mse.detach(),
            "adapt/grad_norm": grad_norm,
        }

    @torch.no_grad()
    def compute_value(self, tensordict: TensorDict):
        return self.critic(tensordict)
    
    @torch.no_grad()
    def compute_advantage(
        self, 
        tensordict: TensorDict,
        critic: Mod, 
        adv_key: str="adv",
        ret_key: str="ret",
        clamp_reward: bool = True,  # avoid suicide due to negative rewards
    ):
        keys = tensordict.keys(True, True)
        if not ("state_value" in keys and ("next", "state_value") in keys):
            # flatten (not view): camera / sliced tensors may be non-contiguous,
            # and TensorDict.view() uses tensor.view which then fails.
            with tensordict.flatten() as tensordict_flat:
                critic(self.vecnorm(tensordict_flat))
                critic(self.vecnorm(tensordict_flat["next"]))

        values = tensordict["state_value"]
        next_values = tensordict["next", "state_value"]

        rewards = tensordict[REWARD_KEY]
        if isinstance(rewards, TensorDict):
            rewards = torch.concat(list(rewards.values()), dim=-1)
        rewards = rewards.sum(-1, keepdim=True)
        tensordict["next", "reward_aggregated"] = rewards
        if clamp_reward:
            rewards = rewards.clamp_min(0.0)
        # scale according to the effective horizon
        rewards = rewards * (1. - self.gae.gamma)

        discount = tensordict["next", "discount"]
        terms = tensordict[TERM_KEY]
        dones = tensordict[DONE_KEY]

        adv, ret = self.gae(rewards, terms, dones, values, next_values, discount)

        tensordict.set(adv_key, adv)
        tensordict.set(ret_key, ret)
        return tensordict

    def _augment_symmetry(self, tensordict: TensorDict) -> TensorDict:
        symmetry = tensordict.empty()
        symmetry[ACTION_KEY] = self.act_transform(tensordict[ACTION_KEY])
        symmetry[REFERENCE_KEY] = self.reference_transform(tensordict[REFERENCE_KEY])
        symmetry[OBS_KEY] = self.obs_transform(tensordict[OBS_KEY])
        symmetry["action_log_prob"] = tensordict["action_log_prob"]
        symmetry["adv"] = tensordict["adv"]
        symmetry["ret"] = tensordict["ret"]
        symmetry["is_init"] = tensordict["is_init"]
        return torch.cat([tensordict, symmetry])

    @ScopedTimer("ppo_update")
    def _update(
        self,
        tensordict: TensorDict,
        actor: ProbabilisticActor,
        *,
        symmetry_augmented: bool = False,
    ):
        self.vecnorm(tensordict)
        
        valid = (~tensordict["is_init"]).float()
        valid_cnt = valid.sum()
        action_data = tensordict[ACTION_KEY]
        log_probs_data = tensordict["action_log_prob"]
        actor(tensordict)
        dist = IndependentNormal(tensordict["loc"], tensordict["scale"])
        log_probs = dist.log_prob(action_data)
        entropy = (dist.entropy().reshape_as(valid) * valid).sum() / valid_cnt

        adv = tensordict["adv"] # [bsize, 1]
        ret = tensordict["ret"] # [bsize, 1]
        log_ratio = (log_probs - log_probs_data).reshape_as(adv) # [bsize, 1]
        ratio = torch.exp(log_ratio)
        clamped = ((ratio.detach() - 1.0).abs() > self.clip_param).reshape_as(ret)
        
        policy_loss = self.actor_loss_fn(ratio, adv, self.clip_param)
        entropy_loss = - self.entropy_coef * entropy

        values = self.critic(tensordict)["state_value"]
        value_loss = self.critic_loss_fn(ret, values)
        value_loss = (value_loss.reshape_as(valid) * valid).sum() / valid_cnt

        loss = policy_loss + entropy_loss + value_loss
        self.opt_policy.zero_grad()
        loss.backward()

        # Light RL on vision: shrink CNN grads before clip/step so fusion/head
        # keep the main PPO step size (Muon/AdamW share one lr).
        visual_scale = self.cfg.student_ppo_visual_lr_scale
        if (
            self.cfg.stage == "student2"
            and visual_scale > 0
            and visual_scale != 1.0
            and self.visual_encoder is not None
        ):
            for param in self.visual_encoder.parameters():
                if param.grad is not None:
                    param.grad.mul_(visual_scale)

        policy_params = [p for m in self._ppo_policy_modules for p in m.parameters()]
        if self.should_reduce_grads:
            for param in policy_params:
                if param.grad is None:
                    continue
                distr.all_reduce(param.grad, op=distr.ReduceOp.SUM)
                param.grad /= self.world_size
            for param in self.critic.parameters():
                if param.grad is None:
                    continue
                distr.all_reduce(param.grad, op=distr.ReduceOp.SUM)
                param.grad /= self.world_size

        actor_grad_norm = nn.utils.clip_grad_norm_(policy_params, self.max_grad_norm)
        critic_grad_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.opt_policy.step()
        
        with torch.no_grad():
            explained_var = 1 - F.mse_loss(values, ret) / ret.var()
            clipfrac = clamped.float().mean()
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            if symmetry_augmented:
                bsize = tensordict.shape[0] // 2
                symmetry_loss = F.mse_loss(dist.mean[bsize:], self.act_transform(dist.mean[:bsize]))
            else:
                symmetry_loss = dist.mean.new_zeros(())
            actor_feature_norm = torch.norm(tensordict["_actor_feature"], dim=-1).mean()
            critic_feature_norm = torch.norm(tensordict["_critic_feature"], dim=-1).mean()
        return {
            "actor/policy_loss": policy_loss.detach(),
            "actor/entropy": entropy.detach(),
            "actor/grad_norm": actor_grad_norm,
            "actor/clamp_ratio": clipfrac,
            "actor/approx_kl": approx_kl,
            "actor/symmetry_loss": symmetry_loss.detach(),
            "actor/feature_norm": actor_feature_norm.detach(),
            "critic/value_loss": value_loss.detach(),
            "critic/grad_norm": critic_grad_norm,
            "critic/explained_var": explained_var,
            "critic/feature_norm": critic_feature_norm.detach(),
        }

    def state_dict(self):
        state_dict = OrderedDict()
        for name, module in self.named_children():
            if isinstance(module, DDP):
                module = module.module
            state_dict[name] = module.state_dict()
        
        if self.reference_transform is not None:
            state_dict["reference_transform"] = self.reference_transform.state_dict()
        if self.obs_transform is not None:
            state_dict["obs_transform"] = self.obs_transform.state_dict()
        if self.extero_transform is not None:
            state_dict["extero_transform"] = self.extero_transform.state_dict()
        if self.act_transform is not None:
            state_dict["act_transform"] = self.act_transform.state_dict()
        return state_dict
    
    def load_state_dict(self, state_dict, strict=True):
        # Present only after student stages; teacher ckpts omit these.
        student_only = {
            "actor_student",
            "visual_encoder",
            "student_fusion",
            "student_action_head",
        }
        succeed_keys = []
        skipped_keys = []
        failed_keys = []
        for name, module in self.named_children():
            if isinstance(module, DDP):
                module = module.module
            _state_dict = state_dict.get(name, None)
            if not _state_dict:
                if name in student_only:
                    skipped_keys.append(name)
                    continue
                _state_dict = {}
            try:
                # Teacher → student: vecnorm may grow RGB extero VecNorm buffers.
                # Depth uses fixed DepthNormalize (stateless) instead of VecNorm.
                # strict=False keeps policy/reference running stats from the teacher.
                module_strict = False if name == "vecnorm" else strict
                incompatible = module.load_state_dict(_state_dict, strict=module_strict)
                if name == "vecnorm" and incompatible.missing_keys:
                    print(
                        "[Info]: vecnorm partial load — "
                        f"{len(incompatible.missing_keys)} new-extero keys left at init "
                        "(expected from a teacher ckpt)."
                    )
                succeed_keys.append(name)
            except Exception as e:
                warnings.warn(f"Failed to load state dict for {name}: {str(e)}")
                failed_keys.append(name)

        if skipped_keys:
            print(
                "[Info]: Skipped modules absent from checkpoint "
                f"(init / seed later): {skipped_keys}."
            )
        # Teacher ckpt has no student fusion/head — copy from the just-loaded teacher.
        if (
            "student_fusion" in skipped_keys
            or "student_action_head" in skipped_keys
        ):
            self._seed_student_from_teacher()

        print(f"Successfully loaded {succeed_keys}.")
        if failed_keys:
            print(f"Failed to load {failed_keys}.")
        return failed_keys


def effective_rank(X: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """
    Effective rank (entropy of normalized squared singular values) for a matrix X of shape [n, d].
    Uses p_i = σ_i² / Σσ_j² so p is the proportion of variance in each principal direction.
    Lower values indicate loss of expressivity (variance concentrated in few dimensions).
    """
    X = X.reshape(-1, X.shape[-1])
    if X.numel() == 0 or X.shape[0] < 2 or X.shape[1] < 2:
        return torch.tensor(0.0, device=X.device, dtype=X.dtype)
    S = torch.linalg.svdvals(X)
    S = S[S > eps]
    if S.numel() == 0:
        return torch.tensor(0.0, device=X.device, dtype=X.dtype)
    S2 = S.square()
    p = S2 / S2.sum().clamp_min(eps)
    entropy = -(p * (p + eps).log()).sum()
    return entropy.exp()
