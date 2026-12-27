"""Real Teacher checkpoint, fixed random observations, no simulator."""

from types import SimpleNamespace
from pathlib import Path
import torch
from torchrl.data import Composite, Unbounded
from hoi1_learning.ppo_distill import (
    PPODistillConfig,
    GRU_HIDDEN,
    DistillTrackingTeacher,
    VecNorm,
)
from hoi1_learning._flat_tracking import LAYOUT
from active_adaptation.utils.symmetry import SymmetryTransform
from active_adaptation.learning.ppo.ppo_symaug import PPOConfig, PPOPolicy


def check(path):
    torch.manual_seed(2)
    torch.set_num_threads(2)
    n = 8
    raw = torch.load(path, map_location="cpu", weights_only=False)["policy"]
    dims = dict(LAYOUT, longterm=81, mode=9, supervision=1)

    class Group(dict):
        is_functional = False

        def __init__(self, d):
            self.split = [d]

        def symmetry_transform(self):
            d = self.split[0]
            return SymmetryTransform(torch.arange(d), torch.ones(d))

    spec = Composite({k: Unbounded((n, d)) for k, d in dims.items()}, shape=(n,))
    env = SimpleNamespace(
        observation_spec=spec,
        action_spec=Unbounded((n, 41)),
        reward_spec=None,
        observation_groups={k: Group(d) for k, d in dims.items()},
        action_manager=Group(41),
        command_manager=None,
    )
    cfg = PPODistillConfig(
        flat_tracking=True,
        stage="teacher",
        symaug=True,
        store_transitions=True,
        teacher_keys=tuple(LAYOUT),
        in_keys=tuple(LAYOUT),
        muon=True,
        num_minibatches=2,
    )
    ref = PPOPolicy.from_env(
        PPOConfig(
            in_keys=tuple(LAYOUT), muon=True, entropy_coef=0.0005, num_minibatches=2
        ),
        env,
        "cpu",
    )
    assert not ref.load_state_dict(raw)
    teacher = cfg.get_class().from_env(cfg, env, "cpu")
    assert not teacher.load_state_dict(raw)
    saved = teacher.state_dict()

    def student(stage, final=False):
        c = PPODistillConfig(
            stage=stage,
            flat_tracking=True,
            muon=True,
            num_minibatches=2,
            train_every=4,
            ppo_epochs=1,
            in_keys=tuple(dims),
            teacher_keys=tuple(LAYOUT),
            student_keys=("policy", "extero", "longterm", "mode"),
            privileged_in_keys=("goal", "future"),
            condition_keys=("longterm", "mode"),
            gru_reads_mode=True,
            goal_only_ppo=final,
            tracking_prior=True,
        )
        return c.get_class().from_env(c, env, "cpu")

    s = student("student1")
    assert not s.load_state_dict(saved)
    td = spec.rand()
    td["adapt_hx"] = torch.zeros(n, GRU_HIDDEN)
    td["is_init"] = torch.zeros(n, 1, dtype=torch.bool)
    td["supervision"] = torch.ones(n, 1)
    with torch.no_grad(), VecNorm.freeze():
        expected = ref.get_rollout_policy("eval", critic=True)(td.clone())
        check = teacher.get_rollout_policy("eval", critic=True)(td.clone())
        actual = s.teacher_obs(s.preproc(td.clone()))
        s.actor(actual)
        s.critic(actual)
        for k in ["_obs_normed", "loc", "scale", "state_value"]:
            print(k, "max_abs_error", float((expected[k] - actual[k]).abs().max()))
            for other in (check, actual):
                torch.testing.assert_close(expected[k], other[k], rtol=0, atol=0)
        for stage in (s,):
            no_ref = td.exclude("future", "goal", "supervision")
            a = stage.get_rollout_policy("eval")(no_ref.clone())
            b = stage.get_rollout_policy("eval")(td.clone())
            torch.testing.assert_close(a["loc"], b["loc"], atol=0, rtol=0)
    s.on_stage_start("", env)
    before = [p.detach().clone() for p in s.encoder_student.parameters()]
    with torch.no_grad():
        data = torch.stack(
            [s.get_rollout_policy("train", True)(td.clone()) for _ in range(4)], 1
        )
    print(s.train_op(data))
    assert any(
        not torch.equal(a, b) for a, b in zip(before, s.encoder_student.parameters())
    )
    for name in ["actor", "critic", "expert_actor"]:
        for k, v in getattr(s, name).state_dict().items():
            assert torch.equal(v, saved["actor" if name == "expert_actor" else name][k])
    for final in [False, True]:
        nxt = student("student2", final)
        nxt.load_state_dict(s.state_dict())
        nxt.on_stage_start("", env)
        with torch.no_grad():
            roll = nxt.get_rollout_policy("train", True)
            data = torch.stack([roll(td.clone()) for _ in range(4)], 1)
            nxt.get_rollout_policy("eval")(td.exclude("goal", "future", "supervision"))
            data["next", "state_value"] = data["state_value"].clone()
            for k in ["done", "terminated"]:
                data["next", k] = torch.zeros(n, 4, 1, dtype=torch.bool)
            data["next", "discount"] = torch.ones(n,4,1)
            data["next", "reward"] = torch.randn(n, 4, 1)
        stats = nxt.train_op(data)
        print(
            "S3" if final else "S2",
            stats.get("actor/policy_loss"),
            stats.get("distill/feat_loss"),
        )
        assert ("distill/feat_loss" in stats) != final
        assert all(torch.isfinite(p).all() for p in nxt.parameters())
        assert any((p != 0).any() for p in nxt.encoder_condition.parameters())
        s = nxt
    print("PASS")


if __name__ == "__main__":
    import sys

    check(Path(sys.argv[1]))
