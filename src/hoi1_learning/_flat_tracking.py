"""Frozen flat tracking inputs shared by the distillation stages."""

import torch
from torch import nn
from tensordict.nn import TensorDictModule as Mod, TensorDictSequential as Seq
from active_adaptation.learning.modules import CatTensors, VecNorm

# Hydra resolves keys in task observation order, NOT in command-line order.
LAYOUT = {"goal": 36, "future": 504, "extero": 186, "policy": 545}
PRIV = ("goal", "future")
SHARED = ("extero", "policy")
WIDTH = sum(LAYOUT[k] for k in PRIV)


class TrackingNorm(VecNorm):
    """Keep the same affine transformation used by the teacher, even during DAgger."""

    def forward(self, x):
        return self._normalize(x)


def load_teacher(student, state):
    """Split the single normalizer by resolved observation order. No partial transfers."""
    if tuple(state["in_keys"]) != tuple(LAYOUT):
        raise ValueError(f"Unexpected teacher observation order: {state['in_keys']}")
    sizes = {k: len(state["obs_transforms"][k]["perm"]) for k in LAYOUT}
    if sizes != LAYOUT or state.get("tracking_layout", LAYOUT) != LAYOUT:
        raise ValueError(f"Unexpected tracking dimensions: {sizes}")
    frozen = state["preproc"]
    start = 0
    for key, size in LAYOUT.items():
        norm = student.preproc[student.in_keys.index(key)].module
        stats = {}
        for name in norm.state_dict():
            buf = frozen[f"module.1.module.{name}"]
            stats[name] = (
                buf[start : start + size].clone() if name in ("sum", "ssq") else buf
            )
        norm.load_state_dict(stats, strict=True)
        start += size
    student.actor.load_state_dict(state["actor"], strict=True)
    student.critic.load_state_dict(state["critic"], strict=True)
    student.expert_actor.load_state_dict(state["actor"], strict=True)
    print(
        "Imported flat teacher: exact Actor, Critic, VecNorm; GRU initialized separately.",
        flush=True,
    )


def make_paths(policy, fake, normed, gru):
    cfg = policy.cfg
    dims = {k: fake[k].shape[-1] for k in LAYOUT}
    if (
        dims != LAYOUT
        or tuple(cfg.privileged_in_keys) != PRIV
        or tuple(cfg.condition_keys) != ("longterm", "mode")
    ):
        raise ValueError(f"Check reference keys and tracking dimensions: {dims}")
    if (
        tuple(cfg.student_keys) != ("policy", "extero", "longterm", "mode")
        or not cfg.gru_reads_mode
    ):
        raise ValueError(
            "Student expects current state, terminal goal and contact request only"
        )

    def cat(keys, out):
        return CatTensors([normed(k) for k in keys], out, del_keys=False, sort=False)

    policy.encoder_teacher = Seq(cat(PRIV, "_priv_feature"))
    policy.encoder_shared = Seq(cat(SHARED, "_share_feature"))
    policy.encoder_student = Seq(
        cat(cfg.student_keys, "_student_enc_inp"),
        Mod(
            gru(WIDTH),
            ["_student_enc_inp", "is_init", "adapt_hx"],
            ["_priv_pred", ("next", "adapt_hx")],
        ),
    )
    # A zero-initialized skip lets PPO adapt the missing channels to a new request.
    # It never changes the real teacher's features, and is frozen during Student1.
    dim = sum(fake[k].shape[-1] for k in cfg.condition_keys)
    policy.encoder_condition = Seq(
        cat(cfg.condition_keys, "_condition_enc_inp"),
        Mod(nn.Linear(dim, WIDTH), ["_condition_enc_inp"], ["_condition_feature"]),
    )
    policy.teacher_obs = Seq(
        policy.encoder_teacher,
        policy.encoder_shared,
        CatTensors(
            ["_priv_feature", "_share_feature"],
            "_obs_normed",
            del_keys=False,
            sort=False,
        ),
    ).to(policy.device)
    policy.student_obs = student_path(policy, policy.encoder_student)


def student_path(policy, encoder):
    return Seq(
        encoder,
        policy.encoder_shared,
        policy.encoder_condition,
        Mod(torch.add, ["_priv_pred", "_condition_feature"], ["_student_priv"]),
        CatTensors(
            ["_student_priv", "_share_feature"],
            "_obs_normed",
            del_keys=False,
            sort=False,
        ),
    ).to(policy.device)
