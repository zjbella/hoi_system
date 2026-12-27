"""PPO Teacher, recurrent latent distillation and student PPO.

Use scripts/train_minimal_stage.sh to set the stage and observation groups.
The grasp Teacher uses a separate reflection loss on policy means. Its PPO
likelihood ratios and critic targets use only the original collected samples.
"""

from __future__ import annotations

import warnings
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional, TYPE_CHECKING, Tuple
import einops

import copy
import torch
import torch.distributed as distr
import torch.nn as nn
import torch.nn.functional as F
import torch.utils._pytree as pytree
from hydra.core.config_store import ConfigStore
from tensordict import TensorDict
from tensordict.nn import (
    TensorDictModule as Mod,
    TensorDictModuleBase,
    TensorDictSequential as Seq,
)
from torchrl.data import Composite, TensorSpec, Unbounded
from torchrl.modules import ProbabilisticActor
from torchrl.envs.transforms import TensorDictPrimer

import active_adaptation as aa
from active_adaptation.learning.modules import (
    CatTensors,
    IndependentNormal,
    MLP,
    VecNorm,
)
from active_adaptation.learning.modules.rnn import set_recurrent_mode, recurrent_mode
from active_adaptation.learning.ppo.common import (
    ACTION_KEY,
    DONE_KEY,
    OBS_KEY,
    OBS_PRIV_KEY,
    REWARD_KEY,
    TERM_KEY,
    Actor,
    Critic,
    GAE,
    make_batch,
    make_mlp,
    ppo_clipped_loss,
    resolve_clip_param,
    soft_copy_,
    hard_copy_
)
from active_adaptation.learning.utils.distributed import unwrap_ddp, wrap_ddp
from active_adaptation.learning.utils.opt import MuonAdamWWrapper
from active_adaptation.utils.profiling import ScopedTimer
from active_adaptation.utils.symmetry import SymmetryTransform

if TYPE_CHECKING:
    from active_adaptation.envs.env_base import _EnvBase

GRU_HIDDEN = 128


def _normed_key(key: str) -> str:
    return f"_{key}_normed"

@dataclass
class PPODistillConfig:
    """Configuration for the blank standalone PPO baseline."""

    _target_: str = "hoi1_learning.ppo_distill.PPODistillConfig"

    name: str = "ppo_distill"
    train_every: int = 32
    ppo_epochs: int = 4
    distill_epochs: int = 2
    action_distill_coef: float = 0.1
    wrist_teacher_path: str = ""
    wrist_teacher_coef: float = 0.0
    student1_frac_start: float = 0.0
    student1_frac_end: float = 0.95
    student1_frac_warmup: float = 0.05
    num_minibatches: int = 4
    lr: float = 5e-4
    desired_kl: Optional[float] = None
    clip_param: Any = (0.2, 0.2)
    entropy_coef: float = 0.0005
    pred_std: bool = False
    clamp_reward: bool = False

    actor_num_units: Tuple[int, ...] = (256, 256, 256)
    critic_num_units: Tuple[int, ...] = (512, 256, 256)
    encoder_num_units: Tuple[int, ...] = (128,) #hidden layer size
    # priv_feature_dim = cfg.encoder_num_units[-1]
    activation: str = "Mish"

    symaug: bool = False
    teacher_symmetry_coef: float = 0.0
    digit_posture_coef: float = 0.0
    posture_scope: str = "digits"
    muon: bool = False
    compile: bool = False
    use_ddp: bool = True
    store_transitions:bool = False

    # Regex patterns are resolved to concrete observation group names by
    # active_adaptation.helpers.make_env_policy before ``from_env`` is called.
    in_keys: Any = None
    privileged_in_keys: Any = (OBS_PRIV_KEY,)
    student_keys : Any = (OBS_KEY,)
    teacher_keys : Any = (OBS_KEY,OBS_PRIV_KEY)
    condition_keys: Any = (OBS_KEY,)
    gru_reads_mode: bool = False
    flat_tracking: bool = False
    tracking_prior: bool = False
    goal_only_ppo: bool = False

    stage: str = "teacher"

    def __post_init__(self):
        if self.stage not in ("teacher", "student1", "student2"):
            raise ValueError(f"stage must be 'teacher','student1' or 'student2', got {self.stage!r}")

        if isinstance(self.student_keys, str):
            self.student_keys = (self.student_keys,)
        else:
            self.student_keys = tuple(self.student_keys)

        if isinstance(self.teacher_keys, str):
            self.teacher_keys = (self.teacher_keys,)
        else:
            self.teacher_keys = tuple(self.teacher_keys)

        if isinstance(self.privileged_in_keys, str):
            self.privileged_in_keys = (self.privileged_in_keys,)
        else:
            self.privileged_in_keys = tuple(self.privileged_in_keys)

        if self.in_keys is None:
            all_keys = self.student_keys + self.teacher_keys
            in_keys = list(dict.fromkeys(all_keys))
            self.in_keys = tuple(in_keys)
        elif isinstance(self.in_keys, str):
            self.in_keys = (self.in_keys,)
        else:
            self.in_keys = tuple(self.in_keys)

        self.actor_num_units = tuple(self.actor_num_units)
        self.critic_num_units = tuple(self.critic_num_units)
        self.encoder_num_units = tuple(self.encoder_num_units)

        if self.teacher_symmetry_coef < 0 or (self.teacher_symmetry_coef and
                                              (not self.symaug or self.stage != "teacher")):
            raise ValueError("Teacher equivariance requires stage=teacher and symaug")
        if self.posture_scope not in ("digits", "arms", "all"):
            raise ValueError("Unknown teacher driving-joint subset")
        if self.digit_posture_coef < 0 or (self.digit_posture_coef and
                (self.stage != "teacher" or (self.symaug and not self.teacher_symmetry_coef))):
            raise ValueError("Digit supervision uses original teacher samples exclusively")
        if not self.in_keys:
            raise ValueError("in_keys must contain at least one observation group")
        if not self.student_keys:
            raise ValueError("student_keys must contain at least one observation group")
        if not self.teacher_keys:
            raise ValueError("teacher_keys must contain at least one observation group")
        if not self.privileged_in_keys:
            raise ValueError("privileged_in_keys must contain at least one observation group")
        if self.train_every <= 0:
            raise ValueError("train_every must be positive")
        if self.ppo_epochs <= 0:
            raise ValueError("ppo_epochs must be positive")
        if self.num_minibatches <= 0:
            raise ValueError("num_minibatches must be positive")
        if not 0.0 <= self.student1_frac_start <= 1.0:
            raise ValueError("student1_frac_start must be in [0, 1]")
        if not 0.0 <= self.student1_frac_end <= 1.0:
            raise ValueError("student1_frac_end must be in [0, 1]")
        if not 0.0 <= self.student1_frac_warmup <= 1.0:
            raise ValueError("student1_frac_warmup must be in [0, 1]")
        if self.action_distill_coef < 0.0:
            raise ValueError("action_distill_coef must be non-negative")
        if not self.actor_num_units or not self.critic_num_units:
            raise ValueError("actor_num_units and critic_num_units must be non-empty")
        if not hasattr(nn, self.activation):
            raise ValueError(f"Unknown torch activation: {self.activation!r}")

    def get_class(self):
        if self.flat_tracking and self.stage == "teacher":
            return DistillTrackingTeacher
        return PPODistillPolicy


cs = ConfigStore.instance()
cs.store(name="hoi.ppo_distill", node=PPODistillConfig(stage="teacher"), group="algo")
cs.store(name="hoi.ppo_distill_stu", node=PPODistillConfig(stage="student1"), group="algo")
cs.store(name="hoi.ppo_distill_stu2", node=PPODistillConfig(stage="student2"), group="algo")

def _sync_vecnorm(module: nn.Module):
    if isinstance(module, VecNorm):
        module.synchronize(mode="broadcast")

class GRU(nn.Module):
    """Step / sequence GRU cell with episode resets (from ``ppo_facet``)."""

    def __init__(self, input_size, hidden_size, burn_in: bool = False) -> None:
        super().__init__()
        self.gru = nn.GRUCell(input_size, hidden_size)
        self.ln = nn.LayerNorm(hidden_size)
        self.burn_in = burn_in

    def forward(self, x: torch.Tensor, is_init: torch.Tensor, hx: torch.Tensor):
        if recurrent_mode():
            N, T = x.shape[:2]
            hx = hx[:, 0]
            output = []
            reset = 1.0 - is_init.float().reshape(N, T, 1)
            for i, x_t, reset_t in zip(range(T), x.unbind(1), reset.unbind(1)):
                hx = self.gru(x_t, hx * reset_t)
                if self.burn_in and i < T // 4:
                    hx = hx.detach()
                output.append(hx)
            output = torch.stack(output, dim=1)
            output = self.ln(output)
            return output, einops.repeat(hx, "b h -> b t h", t=T)
        else:
            hx = self.gru(x, hx * (1.0 - is_init.float()))
            output = self.ln(hx)
            return output, hx


class GRUModule(nn.Module):
    """MLP → GRU → residual out head (FACET adapt module)."""

    def __init__(self, dim: int, split=None):
        super().__init__()
        self.split = split
        self.mlp = make_mlp([GRU_HIDDEN, GRU_HIDDEN])
        self.gru = GRU(GRU_HIDDEN, hidden_size=GRU_HIDDEN)
        self.out = nn.LazyLinear(dim)

    def forward(self, x, is_init, hx):
        out1 = self.mlp(x)
        out2, hx = self.gru(out1, is_init, hx)
        out3 = self.out(out2 + out1)
        if self.split is None:
            out = (out3,)
        else:
            out = torch.split(out3, self.split, dim=-1)
        return out + (hx.contiguous(),)


def _mask_like(mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Make an env-level mask broadcast safely to ``target``."""
    while mask.ndim > target.ndim:
        mask = mask.squeeze(-1)
    while mask.ndim < target.ndim:
        mask = mask.unsqueeze(-1)
    return mask


class MixedTeacherStudentRollout(nn.Module):
    """Rollout with teacher/student action mixing.

    Each environment chooses teacher or student at episode start. The
    probability of choosing student is read from ``parent.student_frac`` so
    ``step_schedule`` can change it during training without rebuilding this
    module.
    """

    def __init__(
        self,
        parent: "PPODistillPolicy",
        preproc: nn.Module,
        teacher_obs: nn.Module,
        student_obs: nn.Module,
        actor: nn.Module,
        critic: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.parent = parent
        self.preproc = preproc
        self.teacher_obs = teacher_obs
        self.student_obs = student_obs
        self.actor = actor
        self.critic = critic
        self.policy_selection: Optional[torch.Tensor] = None

    def forward(self, tensordict: TensorDict):
        tensordict = self.preproc(tensordict)

        is_init = tensordict["is_init"].reshape(-1)
        num_envs = is_init.shape[0]
        if (self.policy_selection is None
            or self.policy_selection.shape[0] != num_envs
            or self.policy_selection.device != is_init.device):
            self.policy_selection = torch.zeros(
                num_envs, 1, dtype=torch.bool, device=is_init.device
            )

        if is_init.any():
            ids = is_init.nonzero().squeeze(-1)
            rand = torch.rand(len(ids), 1, device=is_init.device)
            self.policy_selection[ids] = rand < float(self.parent.student1_frac)

        with torch.no_grad():
            td_teacher = tensordict.copy()
            self.teacher_obs(td_teacher)
            self.actor(td_teacher)

        td_student = tensordict.copy()
        self.student_obs(td_student)
        self.actor(td_student)

        mask = self.policy_selection
        tensordict["student_policy_selection"] = mask.clone()

        tensordict[ACTION_KEY] = torch.where(
            _mask_like(mask, td_student[ACTION_KEY]),
            td_student[ACTION_KEY],
            td_teacher[ACTION_KEY],
        )
        tensordict["action_log_prob"] = torch.where(
            _mask_like(mask, td_student["action_log_prob"]),
            td_student["action_log_prob"],
            td_teacher["action_log_prob"],
        )

        tensordict["teacher_loc"] = td_teacher["loc"].detach()
        tensordict["_priv_feature"] = td_teacher["_priv_feature"].detach()
        if self.critic is not None:
            with torch.no_grad():
                self.critic(td_teacher)
                tensordict["state_value"] = td_teacher["state_value"]
        tensordict["next", "adapt_hx"] = td_student["next", "adapt_hx"]
        return tensordict


class DistillTrackingTeacher(nn.Module):
    """Teacher stage of hoi.ppo_distill. Share the reference PPO kernel by composition.

    No bottleneck, extra inputs or separate auxiliary losses in the expert.
    Save a native flat state and a checked student transfer layout.
    """
    def __init__(self, cfg, core):
        super().__init__()
        self.cfg = cfg
        self.core = core

    @classmethod
    def from_env(cls, cfg, env, device):
        from ._flat_tracking import LAYOUT
        from active_adaptation.learning.ppo.ppo_symaug import PPOConfig, PPOPolicy
        if tuple(cfg.in_keys) != tuple(LAYOUT) or not cfg.symaug or not cfg.store_transitions:
            raise ValueError("Flat tracking requires the native feature order, symmetry and full transitions")
        if cfg.digit_posture_coef or cfg.teacher_symmetry_coef or cfg.wrist_teacher_coef:
            raise ValueError("Auxiliary distill losses are disabled in flat tracking")
        params = {k:getattr(cfg,k) for k in PPOConfig.__dataclass_fields__
                  if hasattr(cfg,k) and k not in ("_target_", "name")}
        core = PPOPolicy.from_env(PPOConfig(**params), env, device)
        layout = {k:len(core.obs_transforms[k].state_dict()["perm"]) for k in core.in_keys}
        if layout != LAYOUT:
            raise ValueError(f"Unknown observation dimensions {layout}")
        print("DistillTrackingTeacher transfer layout",layout,flush=True)
        return cls(cfg,core)

    def get_rollout_policy(self,mode="train",critic=False):
        return self.core.get_rollout_policy(mode,critic)

    def on_stage_start(self,stage,env):
        self.core.on_stage_start(stage,env)

    def train_op(self,data):
        return self.core.train_op(data)

    def compute_value(self,td):
        return self.core.compute_value(td)

    def state_dict(self):
        from ._flat_tracking import LAYOUT
        return self.core.state_dict() | {"tracking_layout":dict(LAYOUT)}

    def load_state_dict(self,state_dict,strict=True):
        if tuple(state_dict["in_keys"]) != tuple(self.core.in_keys):
            raise ValueError("Incompatible teacher observation order")
        failed=self.core.load_state_dict(state_dict,strict=True)
        if failed:
            raise RuntimeError(f"Partial teacher transfer: {failed}")
        return []


class PPODistillPolicy(TensorDictModuleBase):
    """A minimal standalone PPO policy with explicit extension points."""

    def __init__(
        self,
        cfg: PPODistillConfig,
        observation_spec: Composite,
        action_spec: Composite,
        reward_spec: TensorSpec,
        device: str,
        *,
        obs_transforms: Optional[dict[str, SymmetryTransform]] = None,
        act_transform: Optional[SymmetryTransform] = None,
    ):
        super().__init__()
        del reward_spec

        self.cfg = cfg
        self.wrist_prior = None
        self.digit_target = None
        self.device = device
        self.observation_spec = observation_spec
        self.in_keys = tuple(cfg.in_keys)
        self.student_keys = tuple(cfg.student_keys)
        self.teacher_keys = tuple(cfg.teacher_keys)
        self.privileged_in_keys = tuple(cfg.privileged_in_keys)
        self.condition_keys = tuple(cfg.condition_keys)
        self.entropy_coef = cfg.entropy_coef
        self.max_grad_norm = 1.0
        self.clip_param = resolve_clip_param(cfg.clip_param)
        self.actor_loss_fn = ppo_clipped_loss
        self.critic_loss_fn = nn.MSELoss(reduction="none")
        self.gae = GAE(0.99, 0.95)

        fake_input = observation_spec.zero().to(device)
        spec_keys = set(observation_spec.keys(True, True))
        missing_keys = [key for key in self.in_keys if key not in spec_keys]
        if missing_keys:
            raise KeyError(
                f"Missing observation groups {missing_keys}; available groups: "
                f"{sorted(str(key) for key in spec_keys)}"
            )

        priv_obs_dim = sum(int(fake_input[key].shape[-1]) for key in self.privileged_in_keys)
        student_obs_dim = sum(int(fake_input[key].shape[-1]) for key in self.student_keys)
        condition_obs_dim = sum(int(fake_input[key].shape[-1]) for key in self.condition_keys) #included in student obs

        priv_feature_dim = cfg.encoder_num_units[-1]
        actor_input_dim =  3 * priv_feature_dim # shared + priv_feature

        action_dim = int(action_spec.shape[-1])
        Activation = getattr(nn, cfg.activation)

        from ._flat_tracking import LAYOUT, TrackingNorm, make_paths, student_path
        vec_norm_list:list = []
        for key in self.in_keys:
            vec_norm_list.append(
                Mod(
                    (TrackingNorm if cfg.flat_tracking and key in LAYOUT else VecNorm)((int(fake_input[key].shape[-1]),), decay=1.0),
                    [key],
                    [_normed_key(key)]
                )
            )
        self.preproc = Seq(*vec_norm_list).to(device)

        # Keep the same feature and parameter layout throughout transfer.
        # Mask AFTER VecNorm. During Student1 only the GRU sees goal and command.
        if cfg.tracking_prior and (not cfg.gru_reads_mode or tuple(cfg.condition_keys) != ("longterm","mode")):
            raise ValueError("tracking_prior requires a goal and request conditioned GRU")
        if cfg.goal_only_ppo and (not cfg.tracking_prior or cfg.stage != "student2"):
            raise ValueError("goal_only_ppo is the final PPO stage")
        def block(key,enabled):
            return [Mod(lambda x: torch.zeros_like(x) if enabled else x,[key],[key])] if cfg.tracking_prior else []
        if cfg.flat_tracking:
            make_paths(self, fake_input, _normed_key, GRUModule)
            actor_input_dim = sum(LAYOUT.values())
        else:
            self.encoder_teacher = Seq(
                CatTensors([_normed_key(key) for key in self.privileged_in_keys], "_teacher_enc_inp", sort=False),
                *block("_teacher_enc_inp",cfg.goal_only_ppo),
                Mod(
                    MLP(
                        num_units=[priv_obs_dim, *cfg.encoder_num_units],
                        activation=Activation,
                        first_non_muon=True,
                    ),
                    ["_teacher_enc_inp"],
                    ["_priv_feature"],
                )
            ).to(device)

            self.encoder_student = Seq(
                CatTensors([_normed_key(key) for key in self.student_keys if cfg.gru_reads_mode or key not in self.condition_keys], "_student_enc_inp", sort=False),
                Mod(
                    GRUModule(priv_feature_dim, split=None),
                    ["_student_enc_inp", "is_init", "adapt_hx"],
                    ["_priv_pred", ("next", "adapt_hx")],
                ),
            ).to(self.device)

            self.encoder_shared=Seq(
                CatTensors([_normed_key(key) for key in self.student_keys if key not in self.condition_keys], "_shared_enc_inp", sort=False),
                Mod(
                    MLP(
                        num_units=[student_obs_dim-condition_obs_dim, *cfg.encoder_num_units],
                        activation=Activation,
                        first_non_muon=True,
                    ),
                    ["_shared_enc_inp"],
                    ["_share_feature"],
                )
            ).to(device)

            self.encoder_condition = Seq(
                CatTensors([_normed_key(key) for key in self.condition_keys], "_condition_enc_inp", sort=False),
                *block("_condition_enc_inp",cfg.tracking_prior and cfg.stage in ("teacher","student1")),
                Mod(
                    MLP(
                        num_units=[condition_obs_dim, *cfg.encoder_num_units],
                        activation=Activation,
                        first_non_muon=True,
                    ),
                    ["_condition_enc_inp"],
                    ["_condition_feature"],
                )
            )
            self.teacher_obs = Seq(
                self.encoder_teacher,
                self.encoder_shared,
                self.encoder_condition,
                CatTensors(
                    ["_share_feature"] + ["_priv_feature"] + ["_condition_feature"],  # teacher = student + priv_feature
                    "_obs_normed",
                    del_keys=False,
                    sort=False,
                ),
            ).to(device)

            self.student_obs = Seq(
                self.encoder_student,
                self.encoder_shared,
                self.encoder_condition,
                CatTensors(
                    ["_share_feature"] + ["_priv_pred"] + ["_condition_feature"],  # student = student + priv_pred
                    "_obs_normed",
                    del_keys=False,
                    sort=False,
                ),
            ).to(device)

        actor_mlp = MLP(
            num_units=[actor_input_dim, *cfg.actor_num_units],
            activation=Activation,
            first_non_muon=True,
        )
        
        self.actor: ProbabilisticActor = ProbabilisticActor(
            module=Seq(
                Mod(actor_mlp, ["_obs_normed"], ["_actor_feature"]),
                Mod(
                    Actor(action_dim, predict_std=cfg.pred_std),
                    ["_actor_feature"],
                    ["loc", "scale"],
                ),
            ),
            in_keys=["loc", "scale"],
            out_keys=[ACTION_KEY],
            distribution_class=IndependentNormal,
            return_log_prob=True,
        ).to(device)

        # critic use teacher feature
        critic_mlp = MLP(
            num_units=[actor_input_dim, *cfg.critic_num_units],
            activation=Activation,
            first_non_muon=True,
        )
        self.critic = Seq(
            Mod(critic_mlp, ["_obs_normed"], ["_critic_feature"]),
            Mod(Critic(1), ["_critic_feature"], ["state_value"]),
        ).to(device)

        # Materialize the framework's lazy Actor/Critic output heads before init.
        fake_input = self.preproc(fake_input)
        fake_input["is_init"] = torch.ones(fake_input.shape[0], 1, dtype=torch.bool, device=device)
        fake_input["adapt_hx"] = torch.zeros(fake_input.shape[0], GRU_HIDDEN, device=device)

        teacher_fake = self.teacher_obs(fake_input.copy())
        self.actor(teacher_fake)
        self.critic(teacher_fake)

        student_fake = self.student_obs(fake_input.copy())
        self.actor(student_fake)

        def init_(module: nn.Module):
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, 0.1)
                nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, Actor):
                nn.init.orthogonal_(module.actor_mean.weight, 0.01)
                nn.init.constant_(module.actor_mean.bias, 0.0)

        self.encoder_teacher.apply(init_)
        self.encoder_student.apply(init_)
        self.encoder_shared.apply(init_)
        self.encoder_condition.apply(init_)
        self.actor.apply(init_)
        self.critic.apply(init_)

        self.encoder_student_ema = copy.deepcopy(self.encoder_student)
        self.encoder_student_ema.requires_grad_(False)
        if cfg.flat_tracking:
            self.expert_actor = copy.deepcopy(self.actor).requires_grad_(False)
            self.encoder_condition.apply(lambda m: nn.init.zeros_(m.weight) if isinstance(m, nn.Linear) else None)
            self.student_obs_ema = student_path(self, self.encoder_student_ema)
        else:
            self.student_obs_ema = Seq(
                self.encoder_student_ema,
                self.encoder_shared,
                self.encoder_condition,
                CatTensors(
                    ["_share_feature", "_priv_pred", "_condition_feature"],
                    "_obs_normed",
                    del_keys=False,
                    sort=False,
                ),
            ).to(device)

        self.obs_transforms = {
            key: transform.to(device)
            for key, transform in (obs_transforms or {}).items()
        }
        self.act_transform = act_transform.to(device) if act_transform is not None else None

        self.training_keys = [
            "action_log_prob",
            "adv",
            "ret",
            "is_init",
            "adapt_hx",
            *self.in_keys,
            ACTION_KEY,
        ]
        self.student1_training_keys = [
            *self.training_keys,
            "student_policy_selection",
        ]
        self.opt_ppo: Optional[torch.optim.Optimizer] = None
        self.opt_distill: Optional[torch.optim.Optimizer] = None
        self.student1_frac = float(cfg.student1_frac_start)
        self.update = self._update
        self.should_reduce_grads = False
        self.world_size = 1

    #usage: policy = PPODistillPolicy.from_env(cfg,env,device)
    
    @classmethod
    def from_env(cls, cfg: PPODistillConfig, env: _EnvBase, device: str):
        obs_transforms: dict[str, SymmetryTransform] = {}
        act_transform = None
        if cfg.symaug:
            obs_transforms = {
                key: env.observation_groups[key].symmetry_transform()
                for key in cfg.in_keys
            }
            act_transform = env.action_manager.symmetry_transform()

        policy = cls(
            cfg=cfg,
            observation_spec=env.observation_spec,
            action_spec=env.action_spec,
            reward_spec=env.reward_spec,
            device=device,
            obs_transforms=obs_transforms,
            act_transform=act_transform,
        )
        policy.hand_stats = getattr(env.command_manager,"hand_request",None)
        if cfg.digit_posture_coef:
            from ._digit_target import DigitTarget
            policy.digit_target = DigitTarget(env, cfg.posture_scope)
            policy.training_keys.append("digit_target")
        if cfg.wrist_teacher_coef or cfg.wrist_teacher_path:
            if (cfg.stage != "student2" or cfg.symaug or not cfg.wrist_teacher_path
                    or cfg.wrist_teacher_coef <= 0):
                raise ValueError("Wrist prior needs student PPO, no symaug, checkpoint and positive coefficient")
            from ._wrist_teacher import FrozenWristTeacher
            policy.wrist_prior = FrozenWristTeacher(policy, cfg.wrist_teacher_path, env.action_manager.names)
        return policy

    def make_tensordict_primer(self):
        num_envs = self.observation_spec.shape[0]
        spec = Unbounded((num_envs, GRU_HIDDEN), device=self.device)
        return TensorDictPrimer({"adapt_hx": spec}, reset_key="done", expand_specs=False)

    def step_schedule(self, progress: float):
        if self.cfg.stage != "student1":
            return

        progress = float(min(max(progress, 0.0), 1.0))
        warmup = float(self.cfg.student1_frac_warmup)
        if progress <= warmup or warmup >= 1.0:
            self.student1_frac = float(self.cfg.student1_frac_start)
        else:
            t = (progress - warmup) / (1.0 - warmup)
            start = float(self.cfg.student1_frac_start)
            end = float(self.cfg.student1_frac_end)
            self.student1_frac = start + t * (end - start)

    def on_stage_start(self, _stage: str, _env: _EnvBase):
        if aa.is_distributed():
            # A module shared by the critic, live GRU and EMA must not be wrapped
            # in multiple DDP reducers. Sync student gradients explicitly.
            if self.cfg.use_ddp and self.cfg.stage == "teacher":
                self.teacher_obs = wrap_ddp(self.teacher_obs, device_ids=[aa.get_local_rank()],find_unused_parameters=True,static_graph=True)
                self.actor = wrap_ddp(self.actor, device_ids=[aa.get_local_rank()],find_unused_parameters=True,static_graph=True)
            with torch.no_grad():
                for parameter in self.parameters():
                    distr.broadcast(parameter,src=0)
        self.should_reduce_grads = aa.is_distributed() and (not self.cfg.use_ddp or self.cfg.stage != "teacher")
        self.world_size = aa.get_world_size()

        if self.cfg.muon:
            if self.cfg.stage == "teacher":
                self.encoder_teacher.requires_grad_(True)
                self.actor.requires_grad_(True)
                self.critic.requires_grad_(True)
                self.encoder_shared.requires_grad_(True)
                self.encoder_condition.requires_grad_(True)
                self.encoder_student.requires_grad_(False)
                self.opt_ppo = MuonAdamWWrapper(
                    [self.encoder_teacher,self.encoder_shared, self.encoder_condition, self.actor, self.critic],
                    lr=self.cfg.lr,
                    weight_decay=0.01,
                )
            elif self.cfg.stage == "student1":
                self.encoder_teacher.requires_grad_(False)
                self.actor.requires_grad_(False)
                self.critic.requires_grad_(False)
                self.encoder_shared.requires_grad_(False)
                self.encoder_condition.requires_grad_(False)
                self.encoder_student.requires_grad_(True)
                self.student1_frac = float(self.cfg.student1_frac_start)
                self.opt_distill = MuonAdamWWrapper(
                    [self.encoder_student],
                    lr=self.cfg.lr,
                    weight_decay=0.01,
                )
            elif self.cfg.stage == "student2":
                self.encoder_teacher.requires_grad_(False)
                self.actor.requires_grad_(True)
                self.critic.requires_grad_(True)
                self.encoder_shared.requires_grad_(False)
                self.encoder_condition.requires_grad_(True)
                self.encoder_student.requires_grad_(True)
                self.opt_ppo = MuonAdamWWrapper(
                    [self.actor, self.critic, self.encoder_condition],
                    lr=self.cfg.lr,
                    weight_decay=0.01,
                )
                self.opt_distill = MuonAdamWWrapper(
                    [self.encoder_student],
                    lr=self.cfg.lr,
                    weight_decay=0.01,
                )
        else:
            if self.cfg.stage == "teacher":
                self.encoder_teacher.requires_grad_(True)
                self.actor.requires_grad_(True)
                self.critic.requires_grad_(True)
                self.encoder_shared.requires_grad_(True)
                self.encoder_condition.requires_grad_(True)
                self.encoder_student.requires_grad_(False)
                self.opt_ppo = torch.optim.AdamW(
                    [
                        {"params": self.encoder_teacher.parameters()},
                        {"params": self.actor.parameters()},
                        {"params": self.critic.parameters()},
                        {"params": self.encoder_shared.parameters()},
                        {"params": self.encoder_condition.parameters()}
                    ],
                    lr=self.cfg.lr,
                    weight_decay=0.01,
                )
            elif self.cfg.stage == "student1":
                self.encoder_teacher.requires_grad_(False)
                self.actor.requires_grad_(False)
                self.critic.requires_grad_(False)
                self.encoder_shared.requires_grad_(False)
                self.encoder_condition.requires_grad_(False)
                self.encoder_student.requires_grad_(True)
                self.student1_frac = float(self.cfg.student1_frac_start)
                self.opt_distill = torch.optim.AdamW(
                    [
                        {"params": self.encoder_student.parameters()},
                    ],
                    lr=self.cfg.lr,
                    weight_decay=0.01,
                )
            elif self.cfg.stage == "student2":
                self.encoder_teacher.requires_grad_(False)
                self.actor.requires_grad_(True)
                self.critic.requires_grad_(True)
                self.encoder_shared.requires_grad_(False)
                self.encoder_condition.requires_grad_(True)
                self.encoder_student.requires_grad_(True)
                self.opt_ppo = torch.optim.AdamW(
                    [
                        {"params": self.actor.parameters()},
                        {"params": self.critic.parameters()},
                        {"params": self.encoder_condition.parameters()},
                    ],
                    lr=self.cfg.lr,
                    weight_decay=0.01,
                )
                self.opt_distill = torch.optim.AdamW(
                    [{"params": self.encoder_student.parameters()}],
                    lr=self.cfg.lr,
                    weight_decay=0.01,
                )

        self.update = self._update
        if self.cfg.compile and not aa.is_distributed():
            self.update = torch.compile(self._update)

    def get_rollout_policy(self, mode: str = "train", critic: bool = False):
        preproc = self.preproc if mode == "train" else VecNorm.freeze()(self.preproc)
        if self.cfg.flat_tracking and (mode != "train" or self.cfg.stage == "student2"):
            # The deployed policy can run even if reference groups are absent.
            usable = Seq(*(self.preproc[self.in_keys.index(k)] for k in self.student_keys))
            preproc = usable if mode == "train" else VecNorm.freeze()(usable)
        modules: list[nn.Module] = []
        if self.cfg.stage == "teacher":
            modules = [preproc, self.teacher_obs, self.actor]
            if mode == "train" and self.digit_target is not None:
                modules.append(Mod(self.digit_target, [ACTION_KEY], ["digit_target"]))
        elif self.cfg.stage == "student1":
            if mode == "train":
                return MixedTeacherStudentRollout(
                                    self,
                                    preproc,
                                    self.teacher_obs,
                                    self.student_obs_ema,
                                    self.actor,
                                    self.critic if critic else None,
                                )
            else:
                modules = [preproc, self.student_obs, self.actor]
        elif self.cfg.stage == "student2":
            modules = [preproc, self.student_obs_ema, self.actor]
        else:
            raise ValueError(f"Invalid stage: {self.cfg.stage}")
        if critic:
            modules.append(self.critic)
        return Seq(*modules)

    @VecNorm.freeze()
    def train_op(self, tensordict: TensorDict):
        assert VecNorm.FROZEN, "VecNorm must be frozen before training"
        tensordict = tensordict.exclude("stats").to(self.device, non_blocking=True)
        info = {}

        if self.cfg.stage == "teacher":
            info.update(self.train_policy(tensordict.copy()))
        elif self.cfg.stage == "student1":
            info.update(self.train_distillation(tensordict.copy()))
        elif self.cfg.stage == "student2":
            info.update(self.train_policy(tensordict.copy()))
            if not self.cfg.goal_only_ppo:
                info.update(self.train_distillation(tensordict.copy()))
        else:
            raise ValueError(f"Invalid stage: {self.cfg.stage}")
        if self.hand_stats is not None:
            counts = self.hand_stats.counters.clone()
            self.hand_stats.counters.zero_()
            if aa.is_distributed():
                distr.all_reduce(counts)
            for name, row in zip(("native","cross","flip"), counts.cpu().tolist()):
                if row[0]:
                    info[f"execution/{name}_episodes"] = row[0]
                    for label, value in zip(self.hand_stats.labels,row[1:]):
                        info[f"execution/{name}_{label}"] = value/row[0]
        return dict(sorted(info.items()))

    @VecNorm.freeze()
    def train_policy(self, tensordict: TensorDict):
        """Run one PPO update on a rollout shaped ``[num_envs, time]``."""
        if self.opt_ppo is None:
            raise RuntimeError("on_stage_start must be called before train_op")
        self.compute_advantage(tensordict)

        adv = tensordict["adv"]
        adv_mean = adv.mean()
        adv_std = adv.std()
        tensordict["adv"] = (adv - adv_mean) / adv_std.clamp_min(1e-7)

        valid_returns = tensordict["ret"][~tensordict["is_init"]]
        if valid_returns.numel() > 1:
            return_variance = valid_returns.var().clamp_min(1e-7)
        else:
            return_variance = tensordict["ret"].new_tensor(1.0)

        train_data = tensordict.select(*self.training_keys)
        if self.wrist_prior is not None:
            # One frozen teacher pass per rollout. Bound memory on large runs.
            train_data["wrist_target"] = torch.cat([
                self.wrist_prior.targets(chunk) for chunk in train_data.split(512, dim=0)
            ], dim=0)

        if self.cfg.stage == "teacher":
            self.encoder_teacher.requires_grad_(True)
            self.encoder_shared.requires_grad_(True)
            self.encoder_condition.requires_grad_(True)
            self.encoder_student.requires_grad_(False)
            self.actor.requires_grad_(True)
            self.critic.requires_grad_(True)
            actor_encoder = self.teacher_obs
            critic_encoder = self.teacher_obs
            actor = self.actor
        elif self.cfg.stage == "student2":
            self.encoder_teacher.requires_grad_(False)
            self.encoder_shared.requires_grad_(False)
            self.encoder_student.requires_grad_(False)
            self.encoder_student_ema.requires_grad_(False)
            self.encoder_condition.requires_grad_(True)
            self.actor.requires_grad_(True)
            self.critic.requires_grad_(True)
            actor_encoder = self.student_obs_ema
            critic_encoder = self.student_obs_ema if self.cfg.flat_tracking else self.teacher_obs
            actor = self.actor
        else:
            raise ValueError(f"Invalid stage: {self.cfg.stage}")
        
        infos = []
        for _epoch in range(self.cfg.ppo_epochs):
            epoch_kls = []
            if self.cfg.stage == "student2":
                batches = make_batch(train_data, self.cfg.num_minibatches, self.cfg.train_every)
            else:
                batches = make_batch(train_data, self.cfg.num_minibatches)
            for minibatch in batches:
                if self.cfg.symaug:
                    minibatch = self._augment_symmetry(minibatch)
                info = self.update(
                    minibatch, actor_encoder, critic_encoder, actor, return_variance
                )
                infos.append(info)
                epoch_kls.append(info["actor/approx_kl"])

            if self.cfg.desired_kl is not None:
                mean_kl = torch.stack(epoch_kls).mean()
                if aa.is_distributed():
                    distr.all_reduce(mean_kl, op=distr.ReduceOp.SUM)
                    mean_kl /= self.world_size
                self._adapt_learning_rate(float(mean_kl.item()))

        info = pytree.tree_map(
            lambda *values: sum(values).item() / len(values), *infos
        )
        info["actor/lr"] = self.opt_ppo.param_groups[0]["lr"]
        info["critic/adv_mean"] = adv_mean.item()
        info["critic/adv_std"] = adv_std.item()
        info["critic/value_mean"] = tensordict["ret"].mean().item()
        info["critic/value_std"] = tensordict["ret"].std().item()

        rewards = tensordict["next", "reward_aggregated"]
        info["critic/neg_rew_ratio"] = (
            (rewards <= 0.0).float().mean().item()
        )

        if aa.is_distributed():
            self.preproc.apply(_sync_vecnorm)
        return dict(sorted(info.items()))
    
    @set_recurrent_mode(True)
    def train_distillation(self, tensordict: TensorDict):
        """MSE: student GRU features ≈ teacher privileged features (BPTT)."""

        self.encoder_teacher.requires_grad_(False)
        self.encoder_shared.requires_grad_(False)
        self.encoder_condition.requires_grad_(False)
        self.actor.requires_grad_(False)
        self.encoder_student.requires_grad_(True)

        infos = []
        self.preproc(tensordict)

        with torch.no_grad():
            teacher_td = tensordict.copy()
            self.teacher_obs(teacher_td)
            (self.expert_actor if self.cfg.flat_tracking else self.actor)(teacher_td)
            tensordict["teacher_loc"] = teacher_td["loc"].detach()
            tensordict["_priv_feature"] = teacher_td["_priv_feature"].detach()

        for _epoch in range(self.cfg.distill_epochs):
            for minibatch in make_batch(
                tensordict, self.cfg.num_minibatches, self.cfg.train_every
            ):
                student_td=self.actor(self.student_obs(minibatch))

                valid = (~student_td["is_init"]).float()
                # Do not force an incompatible teacher trajectory onto a donor request.
                if "supervision" in student_td.keys():
                    valid = valid * student_td["supervision"]
                valid_cnt = valid.sum().clamp_min(1.0)
                
                feat_loss = F.mse_loss(
                    student_td["_priv_pred"],
                    student_td["_priv_feature"],
                    reduction="none",
                )
                feat_loss = (feat_loss.mean(dim=-1, keepdim=True) * valid).sum() / valid_cnt
                
                action_loss = feat_loss.new_zeros(())
                action_loss = F.mse_loss(
                        student_td["loc"],
                        student_td["teacher_loc"],
                        reduction="none",
                    )
                action_loss = (action_loss.mean(dim=-1, keepdim=True) * valid).sum() / valid_cnt

                loss = feat_loss + self.cfg.action_distill_coef * action_loss
                self.opt_distill.zero_grad(set_to_none=True)
                loss.backward()
                if self.should_reduce_grads:
                    self._all_reduce_gradients(self.encoder_student)
                grad_norm = nn.utils.clip_grad_norm_(
                    self.encoder_student.parameters(), self.max_grad_norm
                )
                self.opt_distill.step()
                infos.append(
                    {
                        "distill/feat_loss": feat_loss.detach(),
                        "distill/action_loss": action_loss.detach(),
                        "distill/grad_norm": grad_norm.detach()
                        if torch.is_tensor(grad_norm)
                        else torch.tensor(grad_norm),
                        "distill/student1_frac": torch.as_tensor(self.student1_frac),
                    }
                )
        if self.cfg.stage=="student1" and aa.is_distributed():
            self.preproc.apply(_sync_vecnorm)
        soft_copy_(self.encoder_student, self.encoder_student_ema, tau=0.04)
        return pytree.tree_map(lambda *xs: sum(xs).item() / len(xs), *infos)
    
    def _adapt_learning_rate(self, mean_kl: float):
        if self.opt_ppo is None or self.cfg.desired_kl is None:
            return
        learning_rate = self.opt_ppo.param_groups[0]["lr"]
        if mean_kl > self.cfg.desired_kl * 2.0:
            learning_rate = max(1e-5, learning_rate / 1.5)
        elif 0.0 < mean_kl < self.cfg.desired_kl / 2.0:
            learning_rate = min(1e-2, learning_rate * 1.5)
        # KL constrains the policy update; keep the critic learning rate fixed.
        self.opt_ppo.param_groups[0]["lr"] = learning_rate

    @torch.no_grad()
    def compute_value(self, tensordict: TensorDict):
        self.preproc(tensordict)
        if self.cfg.flat_tracking and self.cfg.stage == "student2":
            self.student_obs_ema(tensordict)
        else:
            self.teacher_obs(tensordict)
        return self.critic(tensordict)

    @torch.no_grad()
    def compute_advantage(self, tensordict: TensorDict):
        keys = tensordict.keys(True, True)

        if self.cfg.stage in ("teacher","student2"):
            obs_encoder = self.teacher_obs
        else:
            raise RuntimeError(f"compute_advantage is only used in teacher/student2, got {self.cfg.stage}")

        if not ("state_value" in keys and ("next", "state_value") in keys):
            with tensordict.view(-1) as flat:
                self.critic(obs_encoder(self.preproc(flat)))
                self.critic(obs_encoder(self.preproc(flat["next"])))

        rewards = tensordict[REWARD_KEY]
        if isinstance(rewards, TensorDict):
            rewards = torch.concat(list(rewards.values()), dim=-1)
        rewards = rewards.sum(dim=-1, keepdim=True)
        tensordict["next", "reward_aggregated"] = rewards
        if self.cfg.clamp_reward:
            rewards = rewards.clamp_min(0.0)
        rewards = rewards * (1.0 - self.gae.gamma)

        advantages, returns = self.gae(
            rewards,
            tensordict[TERM_KEY],
            tensordict[DONE_KEY],
            tensordict["state_value"],
            tensordict["next", "state_value"],
            tensordict["next", "discount"],
        )
        tensordict["adv"] = advantages
        tensordict["ret"] = returns
        return tensordict

    def _augment_symmetry(self, tensordict: TensorDict):
        mirrored = tensordict.empty()
        for key in self.in_keys:
            transform = self.obs_transforms.get(key)
            mirrored[key] = (
                transform(tensordict[key])
                if transform is not None
                else tensordict[key]
            )
        mirrored[ACTION_KEY] = (
            self.act_transform(tensordict[ACTION_KEY])
            if self.act_transform is not None
            else tensordict[ACTION_KEY]
        )
        for key in (
            "action_log_prob",
            "digit_target",  # padding only, excluded by valid[:bsize]
            "adv",
            "ret",
            "is_init",
            "adapt_hx",
            "student_policy_selection",
        ):
            if key in tensordict.keys(True, True):
                mirrored[key] = tensordict[key]
        return torch.cat([tensordict, mirrored])

    @ScopedTimer("ppo_update")
    @set_recurrent_mode(True)
    def _update(
        self,
        tensordict: TensorDict,
        actor_encoder: nn.Module,
        critic_encoder: nn.Module,
        actor: ProbabilisticActor,
        ret_var: torch.Tensor,
    ):
        assert self.cfg.stage in ("teacher","student2") 
        bsize = tensordict.shape[0] // 2 if self.cfg.symaug else tensordict.shape[0]

        valid = (~tensordict["is_init"]).float()
        if self.cfg.teacher_symmetry_coef:
            # Use only samples collected by the policy in the PPO surrogate.
            # The copied log-prob is not an old-policy likelihood at a mirrored state.
            valid = valid[:bsize]
        valid_cnt = valid.sum().clamp_min(1.0)
        action_data = tensordict[ACTION_KEY]
        log_probs_data = tensordict["action_log_prob"]

        tensordict = self.preproc(tensordict)
        actor_td = actor_encoder(tensordict.copy())
        actor_td = actor(actor_td)
        dist = IndependentNormal(actor_td["loc"], actor_td["scale"])
        sym_fit = action_data.new_zeros(())
        if self.cfg.teacher_symmetry_coef:
            predicted = actor_td["loc"]
            mirrored = self.act_transform(predicted[:bsize].detach())
            sym_fit = ((predicted[bsize:] - mirrored).square().mean(-1, True) * valid).sum() / valid_cnt
            dist = IndependentNormal(predicted[:bsize], actor_td["scale"][:bsize])
            action_data, log_probs_data = action_data[:bsize], log_probs_data[:bsize]
        log_probs = dist.log_prob(action_data)
        entropy = (dist.entropy().reshape_as(valid) * valid).sum() / valid_cnt

        adv = tensordict["adv"][:len(valid)]
        ret = tensordict["ret"][:len(valid)]
        log_ratio = (log_probs - log_probs_data).reshape_as(adv)
        ratio = torch.exp(log_ratio)
        eps_neg, eps_pos = self.clip_param
        ratio_det = ratio.detach()
        clamped_pos = ratio_det > 1.0 + eps_pos
        clamped_neg = ratio_det < 1.0 - eps_neg

        policy_loss = self.actor_loss_fn(ratio, adv, self.clip_param)
        policy_loss = (policy_loss.reshape_as(valid) * valid).sum() / valid_cnt
        entropy_loss = -self.entropy_coef * entropy

        if self.cfg.stage == "student2":
            with torch.no_grad():
                critic_td = actor_td if self.cfg.flat_tracking else critic_encoder(tensordict.copy())
        else:
            critic_td = critic_encoder(tensordict.copy())
        values = self.critic(critic_td)["state_value"]
        value_loss = self.critic_loss_fn(ret, values[:len(valid)])
        value_loss = (value_loss.reshape_as(valid) * valid).sum() / valid_cnt

        loss = policy_loss + entropy_loss + value_loss + self.cfg.teacher_symmetry_coef * sym_fit
        if self.digit_target is not None:
            digit_loss = self.digit_target.loss(actor_td["loc"], tensordict["digit_target"], valid)
            loss = loss + self.cfg.digit_posture_coef * digit_loss
        wrist_l2 = loss.new_zeros(())
        if self.wrist_prior is not None:
            wrist_l2 = self.wrist_prior.loss(
                actor_td["loc"], tensordict["wrist_target"], valid, tensordict["supervision"]
            )
            loss = loss + self.cfg.wrist_teacher_coef * wrist_l2
        self.opt_ppo.zero_grad(set_to_none=True)
        loss.backward()
        if self.should_reduce_grads:
            self._all_reduce_gradients(actor_encoder, actor, self.critic)
        elif aa.is_distributed() and self.cfg.use_ddp:
            self._all_reduce_gradients(self.critic)
        encoder_grad_norm = nn.utils.clip_grad_norm_(
            actor_encoder.parameters(), self.max_grad_norm
        )
        actor_grad_norm = nn.utils.clip_grad_norm_(
            actor.parameters(), self.max_grad_norm
        )
        critic_grad_norm = nn.utils.clip_grad_norm_(
            self.critic.parameters(), self.max_grad_norm
        )
        self.opt_ppo.step()

        with torch.no_grad():
            # value_loss is masked MSE; ret_var is full-rollout masked Var(ret).
            explained_var = 1 - value_loss / ret_var
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            if self.cfg.teacher_symmetry_coef:
                symmetry_loss = sym_fit.detach()
            elif self.cfg.symaug and self.act_transform is not None:
                symmetry_loss = F.mse_loss(
                    dist.mean[bsize:], self.act_transform(dist.mean[:bsize])
                )
            else:
                symmetry_loss = ret.new_zeros(())

        return {
            "actor/policy_loss": policy_loss.detach(),
            "actor/wrist_l2": wrist_l2.detach(),
            **({("actor/digit_posture" if self.cfg.posture_scope == "digits" else f"actor/{self.cfg.posture_scope}_posture"): digit_loss.detach()} if self.digit_target is not None else {}),
            "actor/entropy": entropy.detach(),
            "actor/grad_norm": actor_grad_norm,
            "actor/encoder_grad_norm": encoder_grad_norm,
            "actor/clamp_pos": clamped_pos.float().mean(),
            "actor/clamp_neg": clamped_neg.float().mean(),
            "actor/approx_kl": approx_kl,
            "actor/ppo_sample_frac": valid.mean().detach(),
            "actor/student1_frac": torch.as_tensor(self.student1_frac, device=ret.device),
            "actor/symmetry_loss": symmetry_loss.detach(),
            "critic/value_loss": value_loss.detach(),
            "critic/grad_norm": critic_grad_norm,
            "critic/explained_var": explained_var,
        }

    def _all_reduce_gradients(self, *modules: nn.Module):
        seen: set[int] = set()
        for module in modules:
            for parameter in module.parameters():
                if parameter.grad is None:
                    continue
                param_id = id(parameter)
                if param_id in seen:
                    continue
                seen.add(param_id)
                distr.all_reduce(parameter.grad, op=distr.ReduceOp.SUM)
                parameter.grad /= self.world_size

    def state_dict(self):
        state = OrderedDict()
        for name, module in self.named_children():
            if name == "student_obs_ema":
                continue
            state[name] = unwrap_ddp(module).state_dict()
        state["obs_transforms"] = {
            key: transform.state_dict()
            for key, transform in self.obs_transforms.items()
        }
        if self.act_transform is not None:
            state["act_transform"] = self.act_transform.state_dict()
        state["in_keys"] = list(self.in_keys)
        return state

    def load_state_dict(self, state_dict, strict: bool = True):
        if self.cfg.flat_tracking and "encoder_student" not in state_dict:
            if self.cfg.stage != "student1":
                raise ValueError("Train Student1 before student PPO")
            from ._flat_tracking import load_teacher
            load_teacher(self,state_dict)
            return []
        succeeded = []
        failed = []
        for name, module in self.named_children():
            if name == "student_obs_ema":
                continue
            if name == "encoder_student_ema" and name not in state_dict:
                continue
            try:
                unwrap_ddp(module).load_state_dict(
                    state_dict.get(name, {}), strict=strict
                )
                succeeded.append(name)
            except Exception as error:
                warnings.warn(f"Failed to load {name}: {error}")
                failed.append(name)

        if "encoder_student_ema" not in state_dict:
            hard_copy_(self.encoder_student, self.encoder_student_ema)
            succeeded.append("encoder_student_ema<-encoder_student")

        for key, transform_state in state_dict.get("obs_transforms", {}).items():
            if key in self.obs_transforms:
                self.obs_transforms[key].load_state_dict(transform_state)
        if self.act_transform is not None and "act_transform" in state_dict:
            self.act_transform.load_state_dict(state_dict["act_transform"])

        if failed:
            raise RuntimeError(f"Partial checkpoint transfer: {failed}")
        print(f"Successfully loaded {succeeded}.")
        return failed
