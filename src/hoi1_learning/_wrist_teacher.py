"""Training-only privileged actor. Its modules are deliberately outside student state."""
import copy

import torch
from active_adaptation.learning.modules import VecNorm


class FrozenWristTeacher:
    def __init__(self, policy, path, action_names):
        state = torch.load(path, map_location="cpu", weights_only=False)["policy"]
        self.keys = tuple(state["in_keys"])
        if self.keys != tuple(policy.in_keys) or "supervision" not in self.keys:
            raise ValueError(f"Teacher {self.keys} and student {policy.in_keys} must match")
        names = list(action_names)
        wrist = [names.index(f"{side}_wrist_{axis}_joint")
                 for side in ("left", "right") for axis in ("roll", "pitch", "yaw")]
        self.indices = torch.tensor(wrist, device=policy.device)
        for key in ("preproc", "teacher_obs", "actor"):
            module = copy.deepcopy(getattr(policy, key))
            module.load_state_dict(state[key], strict=True)
            setattr(self, key, module.eval().requires_grad_(False))
        print(f"Frozen wrist teacher {path}, action indices {wrist}", flush=True)

    @torch.no_grad()
    @VecNorm.freeze()
    def targets(self, raw):
        td = raw.select(*self.keys).copy()
        self.teacher_obs(self.preproc(td))
        # Run the distribution parameter network only, without drawing an action.
        return self.actor.get_dist(td).mean.index_select(-1, self.indices).detach()

    def loss(self, student_loc, target, valid, supervision):
        # A and B conflict at handoff. Reuse the environment's smooth gate, with
        # fixed denominator so that near-zero weights cannot get renormalized.
        w = valid * supervision.detach().clamp(0, 1)
        delta = student_loc.index_select(-1, self.indices) - target
        return (w * delta.square().mean(-1, keepdim=True)).sum() / valid.sum().clamp_min(1)
