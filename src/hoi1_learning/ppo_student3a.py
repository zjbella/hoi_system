"""Sparse-goal PPO initialized from the student-side of a Student2 checkpoint."""

from __future__ import annotations

import copy
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import einops
import torch
import torch.nn as nn
from hydra.core.config_store import ConfigStore
from tensordict import TensorDict
from tensordict.nn import TensorDictModule as Mod, TensorDictModuleBase, TensorDictSequential as Seq
from torchrl.data import Composite, TensorSpec, Unbounded
from torchrl.envs.transforms import TensorDictPrimer
from torchrl.modules import ProbabilisticActor

import active_adaptation as aa
import torch.distributed as distr
from active_adaptation.learning.modules import CatTensors, IndependentNormal, MLP, VecNorm
from active_adaptation.learning.modules.rnn import set_recurrent_mode, recurrent_mode
from active_adaptation.learning.ppo.common import (
    ACTION_KEY, DONE_KEY, OBS_KEY, REWARD_KEY, TERM_KEY, Actor, Critic, GAE,
    make_batch, make_mlp, ppo_clipped_loss, resolve_clip_param,
)
from active_adaptation.learning.utils.distributed import unwrap_ddp
from active_adaptation.utils.wandb import parse_checkpoint_path


GRU_HIDDEN = 128


def _normed_key(key: str) -> str:
    return f"_{key}_normed"


class GRU(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.gru = nn.GRUCell(input_size, hidden_size)
        self.ln = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor, is_init: torch.Tensor, hx: torch.Tensor):
        if recurrent_mode():
            n, t = x.shape[:2]
            hx = hx[:, 0]
            outputs = []
            for x_t, init_t in zip(x.unbind(1), is_init.float().reshape(n, t, 1).unbind(1), strict=True):
                hx = self.gru(x_t, hx * (1.0 - init_t))
                outputs.append(hx)
            output = self.ln(torch.stack(outputs, dim=1))
            return output, einops.repeat(hx, "b h -> b t h", t=t)
        hx = self.gru(x, hx * (1.0 - is_init.float()))
        return self.ln(hx), hx


class GRUModule(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.mlp = make_mlp([GRU_HIDDEN, GRU_HIDDEN])
        self.gru = GRU(GRU_HIDDEN, GRU_HIDDEN)
        self.out = nn.LazyLinear(dim)

    def forward(self, x, is_init, hx):
        first = self.mlp(x)
        output, hx = self.gru(first, is_init, hx)
        return self.out(output + first), hx.contiguous()


@dataclass
class PPOStudent3AConfig:
    _target_: str = "hoi1_learning.ppo_student3a.PPOStudent3AConfig"
    name: str = "ppo_student3a"
    student2_checkpoint: str = ""
    train_every: int = 32
    ppo_epochs: int = 4
    num_minibatches: int = 4
    lr: float = 5e-4
    desired_kl: Optional[float] = None
    clip_param: Any = (0.2, 0.2)
    entropy_coef: float = 0.0005
    policy_prior_kl_coef: float = 0.02
    pred_std: bool = False
    clamp_reward: bool = False
    actor_num_units: Tuple[int, ...] = (256, 256, 256)
    critic_num_units: Tuple[int, ...] = (512, 256, 256)
    encoder_num_units: Tuple[int, ...] = (128,)
    activation: str = "Mish"
    student_keys: Any = ("policy", "extero", "longterm")
    in_keys: Any = ("policy", "extero", "longterm")
    freeze_representation: bool = True

    def __post_init__(self):
        self.student_keys = (self.student_keys,) if isinstance(self.student_keys, str) else tuple(self.student_keys)
        self.in_keys = (self.in_keys,) if isinstance(self.in_keys, str) else tuple(self.in_keys)
        self.actor_num_units = tuple(self.actor_num_units)
        self.critic_num_units = tuple(self.critic_num_units)
        self.encoder_num_units = tuple(self.encoder_num_units)
        if self.student_keys != ("policy", "extero", "longterm"):
            raise ValueError("Student3A must retain Student2 keys: (policy, extero, longterm)")
        if self.in_keys != self.student_keys:
            raise ValueError("Student3A in_keys must equal student_keys")
        if self.policy_prior_kl_coef < 0:
            raise ValueError("policy_prior_kl_coef must be non-negative")

    def get_class(self):
        return PPOStudent3APolicy


ConfigStore.instance().store(name="hoi.ppo_student3a", node=PPOStudent3AConfig(), group="algo")


class PPOStudent3APolicy(TensorDictModuleBase):
    def __init__(self, cfg: PPOStudent3AConfig, observation_spec: Composite, action_spec: TensorSpec, reward_spec: TensorSpec, device: str):
        super().__init__()
        del reward_spec
        if not cfg.student2_checkpoint:
            raise ValueError("student2_checkpoint is required")
        self.cfg, self.device = cfg, device
        self.observation_spec = observation_spec
        self.in_keys = tuple(cfg.in_keys)
        self.clip_param = resolve_clip_param(cfg.clip_param)
        self.gae = GAE(0.99, 0.95)
        self.critic_loss_fn = nn.MSELoss(reduction="none")
        fake = observation_spec.zero().to(device)
        missing = [k for k in self.in_keys if k not in observation_spec.keys(True, True)]
        if missing:
            raise KeyError(f"Missing Student3A observations: {missing}")
        dim = sum(int(fake[k].shape[-1]) for k in self.in_keys)
        feature_dim = cfg.encoder_num_units[-1]
        activation = getattr(nn, cfg.activation)
        self.preproc = Seq(*[Mod(VecNorm((int(fake[k].shape[-1]),), decay=1.0), [k], [_normed_key(k)]) for k in self.in_keys]).to(device)
        self.encoder_student = Seq(CatTensors([_normed_key(k) for k in self.in_keys], "_student_enc_inp", sort=False), Mod(GRUModule(feature_dim), ["_student_enc_inp", "is_init", "adapt_hx"], ["_priv_pred", ("next", "adapt_hx")])).to(device)
        self.encoder_shared = Seq(CatTensors([_normed_key(k) for k in self.in_keys], "_shared_enc_inp", sort=False), Mod(MLP([dim, *cfg.encoder_num_units], activation=activation, first_non_muon=True), ["_shared_enc_inp"], ["_share_feature"])).to(device)
        self.student_obs = Seq(self.encoder_student, self.encoder_shared, CatTensors(["_share_feature", "_priv_pred"], "_obs_normed", del_keys=False, sort=False)).to(device)
        action_dim = int(action_spec.shape[-1])
        self.actor = ProbabilisticActor(Seq(Mod(MLP([2 * feature_dim, *cfg.actor_num_units], activation=activation, first_non_muon=True), ["_obs_normed"], ["_actor_feature"]), Mod(Actor(action_dim, predict_std=cfg.pred_std), ["_actor_feature"], ["loc", "scale"])), in_keys=["loc", "scale"], out_keys=[ACTION_KEY], distribution_class=IndependentNormal, return_log_prob=True).to(device)
        self.critic = Seq(Mod(MLP([2 * feature_dim, *cfg.critic_num_units], activation=activation, first_non_muon=True), ["_obs_normed"], ["_critic_feature"]), Mod(Critic(1), ["_critic_feature"], ["state_value"])).to(device)
        fake = self.preproc(fake)
        fake["is_init"] = torch.ones(fake.shape[0], 1, dtype=torch.bool, device=device)
        fake["adapt_hx"] = torch.zeros(fake.shape[0], GRU_HIDDEN, device=device)
        self.actor(self.student_obs(fake.copy())); self.critic(self.student_obs(fake.copy()))
        self._load_student2_checkpoint(cfg.student2_checkpoint)
        self.reference_student_obs = copy.deepcopy(self.student_obs).requires_grad_(False).eval()
        self.reference_actor = copy.deepcopy(self.actor).requires_grad_(False).eval()
        self._initialization_sanity_check(fake)
        if cfg.freeze_representation:
            self.encoder_student.requires_grad_(False); self.encoder_shared.requires_grad_(False)
        self.training_keys = ["action_log_prob", "adv", "ret", "is_init", "adapt_hx", *self.in_keys, ACTION_KEY]
        self.opt = None

    def _load_student2_checkpoint(self, path: str) -> None:
        resolved_path = parse_checkpoint_path(path)
        if resolved_path is None:
            raise FileNotFoundError(f"Could not resolve Student2 checkpoint: {path!r}")
        checkpoint = torch.load(resolved_path, map_location="cpu", weights_only=False)
        state = checkpoint.get("policy", checkpoint)
        required = {"preproc", "encoder_student_ema", "encoder_shared", "actor"}
        missing = sorted(required.difference(state))
        if missing:
            available = ", ".join(sorted(state))
            raise ValueError(
                "student2_checkpoint is not a ppo_distill Student2 checkpoint. "
                f"Missing: {missing}. Available policy modules: [{available}]"
            )
        for name in ("encoder_shared", "actor"):
            getattr(self, name).load_state_dict(state[name], strict=True)
        # Student2 deploys the EMA adaptation encoder(encoder itself is also ok)
        self.encoder_student.load_state_dict(state["encoder_student_ema"], strict=True)
        source_keys = tuple(state.get("in_keys", ()))
        if not source_keys:
            raise ValueError("Student2 checkpoint does not record policy.in_keys")
        source = state["preproc"]
        selected: dict[str, torch.Tensor] = {}
        target_state = self.preproc.state_dict()
        for target_index, key in enumerate(self.in_keys):
            try:
                source_index = source_keys.index(key)
            except ValueError as error:
                raise ValueError(
                    f"Student2 checkpoint has no VecNorm state for Student3A observation {key!r}. "
                    f"Checkpoint keys: {source_keys}"
                ) from error
            source_prefix = f"module.{source_index}."
            target_prefix = f"module.{target_index}."
            source_entries = {
                target_prefix + name[len(source_prefix):]: value
                for name, value in source.items()
                if name.startswith(source_prefix)
            }
            expected = {
                name: value for name, value in target_state.items()
                if name.startswith(target_prefix)
            }
            if set(source_entries) != set(expected):
                raise ValueError(
                    f"Student2 VecNorm structure for {key!r} is incompatible with Student3A: "
                    f"source={sorted(source_entries)}, target={sorted(expected)}"
                )
            mismatched = [
                name for name, value in source_entries.items()
                if value.shape != expected[name].shape
            ]
            if mismatched:
                details = ", ".join(
                    f"{name}: checkpoint={tuple(source_entries[name].shape)}, "
                    f"task={tuple(expected[name].shape)}" for name in mismatched
                )
                raise ValueError(
                    f"Student3A observation {key!r} does not match the Student2 checkpoint. {details}"
                )
            selected.update(source_entries)
        self.preproc.load_state_dict(selected, strict=True)

    @torch.no_grad()
    def _initialization_sanity_check(self, normalized_fake: TensorDict) -> None:
        """Fail early unless the trainable policy exactly matches its frozen prior."""
        current = self.actor(self.student_obs(normalized_fake.copy()))
        reference = self.reference_actor(self.reference_student_obs(normalized_fake.copy()))
        loc_error = (current["loc"] - reference["loc"]).abs().max()
        scale_error = (current["scale"] - reference["scale"]).abs().max()
        if loc_error > 1e-6 or scale_error > 1e-6:
            raise RuntimeError(
                "Student3A initialization does not match frozen Student2 prior: "
                f"loc={loc_error.item():.3e}, scale={scale_error.item():.3e}"
            )

    @classmethod
    def from_env(cls, cfg, env, device):
        return cls(cfg, env.observation_spec, env.action_spec, env.reward_spec, device)

    def make_tensordict_primer(self):
        return TensorDictPrimer({"adapt_hx": Unbounded((self.observation_spec.shape[0], GRU_HIDDEN), device=self.device)}, reset_key="done", expand_specs=False)

    def on_stage_start(self, _stage, _env):
        params = [{"params": self.actor.parameters()}, {"params": self.critic.parameters()}]
        if not self.cfg.freeze_representation:
            params.insert(0, {"params": self.encoder_student.parameters()})
            params.insert(1, {"params": self.encoder_shared.parameters()})
        self.opt = torch.optim.AdamW(params, lr=self.cfg.lr, weight_decay=0.01)

    def get_rollout_policy(self, mode: str = "train", critic: bool = False):
        preproc = self.preproc if mode == "train" else VecNorm.freeze()(self.preproc)
        modules = [preproc, self.student_obs, self.actor]
        if critic:
            modules.append(self.critic)
        return Seq(*modules)

    @torch.no_grad()
    def compute_value(self, tensordict: TensorDict):
        return self.critic(self.student_obs(self.preproc(tensordict)))

    @torch.no_grad()
    def compute_advantage(self, tensordict: TensorDict):
        if not ("state_value" in tensordict.keys(True, True) and ("next", "state_value") in tensordict.keys(True, True)):
            with tensordict.view(-1) as flat:
                self.critic(self.student_obs(self.preproc(flat)))
                self.critic(self.student_obs(self.preproc(flat["next"])))
        rewards = tensordict[REWARD_KEY]
        if isinstance(rewards, TensorDict):
            rewards = torch.concat(list(rewards.values()), dim=-1)
        rewards = rewards.sum(dim=-1, keepdim=True)
        tensordict["next", "reward_aggregated"] = rewards
        if self.cfg.clamp_reward:
            rewards = rewards.clamp_min(0.0)
        advantages, returns = self.gae(rewards * (1.0 - self.gae.gamma), tensordict[TERM_KEY], tensordict[DONE_KEY], tensordict["state_value"], tensordict["next", "state_value"], tensordict["next", "discount"])
        tensordict["adv"], tensordict["ret"] = advantages, returns

    @VecNorm.freeze()
    def train_op(self, tensordict: TensorDict):
        if self.opt is None:
            raise RuntimeError("on_stage_start must run before train_op")
        tensordict = tensordict.exclude("stats").to(self.device, non_blocking=True)
        self.compute_advantage(tensordict)
        tensordict["adv"] = (tensordict["adv"] - tensordict["adv"].mean()) / tensordict["adv"].std().clamp_min(1e-7)
        infos = [self._update(batch) for _ in range(self.cfg.ppo_epochs) for batch in make_batch(tensordict.select(*self.training_keys), self.cfg.num_minibatches, self.cfg.train_every)]
        return {key: torch.stack([info[key] for info in infos]).mean().item() for key in infos[0]}

    @set_recurrent_mode(True)
    def _update(self, tensordict: TensorDict):
        valid = (~tensordict["is_init"]).float()
        count = valid.sum().clamp_min(1.0)
        action, old_log_prob = tensordict[ACTION_KEY], tensordict["action_log_prob"]
        td = self.actor(self.student_obs(self.preproc(tensordict.copy())))
        dist = IndependentNormal(td["loc"], td["scale"])
        log_ratio = (dist.log_prob(action) - old_log_prob).reshape_as(tensordict["adv"])
        ratio = log_ratio.exp()
        policy_loss = (ppo_clipped_loss(ratio, tensordict["adv"], self.clip_param).reshape_as(valid) * valid).sum() / count
        entropy = (dist.entropy().reshape_as(valid) * valid).sum() / count
        values = self.critic(self.student_obs(self.preproc(tensordict.copy())))["state_value"]
        value_loss = (self.critic_loss_fn(tensordict["ret"], values).reshape_as(valid) * valid).sum() / count
        with torch.no_grad():
            ref_input = self.preproc(tensordict.copy())
            ref = self.reference_actor(self.reference_student_obs(ref_input))
            ref_dist = IndependentNormal(ref["loc"], ref["scale"])
        prior_kl = (torch.log(ref_dist.scale / dist.scale) + (dist.scale.square() + (dist.loc - ref_dist.loc).square()) / (2.0 * ref_dist.scale.square()) - 0.5).sum(dim=-1, keepdim=True)
        prior_kl = (prior_kl.reshape_as(valid) * valid).sum() / count
        loss = policy_loss + value_loss - self.cfg.entropy_coef * entropy + self.cfg.policy_prior_kl_coef * prior_kl
        self.opt.zero_grad(set_to_none=True); loss.backward()
        if aa.is_distributed():
            for module in (self.encoder_student, self.encoder_shared, self.actor, self.critic):
                for parameter in module.parameters():
                    if parameter.grad is not None:
                        distr.all_reduce(parameter.grad, op=distr.ReduceOp.SUM)
                        parameter.grad /= aa.get_world_size()
        grad_norm = nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), 1.0)
        self.opt.step()
        approx_kl = ((ratio - 1.0) - log_ratio).mean()
        return {"ppo/policy_loss": policy_loss.detach(), "ppo/value_loss": value_loss.detach(), "ppo/approx_kl": approx_kl.detach(), "policy/entropy": entropy.detach(), "policy/policy_prior_kl": prior_kl.detach(), "policy/policy_prior_kl_coef": prior_kl.new_tensor(self.cfg.policy_prior_kl_coef), "policy/grad_norm": torch.as_tensor(grad_norm, device=self.device)}

    def state_dict(self):
        return OrderedDict((name, unwrap_ddp(module).state_dict()) for name, module in self.named_children() if not name.startswith("reference_"))

    def load_state_dict(self, state_dict, strict: bool = True):
        for name, module in self.named_children():
            if not name.startswith("reference_") and name in state_dict:
                unwrap_ddp(module).load_state_dict(state_dict[name], strict=strict)
