"""Privileged motor intervention for diagnosing the teacher. Never a player score."""

import os

import torch

SERVO = os.getenv("REACH_SERVO") == "1"
CONDITIONS = (
    ("policy", "gentle", "servo", "combined", "repeat")
    if SERVO
    else ("policy", "digits", "arm", "both", "repeat")
)


def choose(r):
    valid = r.pool_host[r.active[r.pool_host].sum(-1) == 1]
    assert len(valid) == 75
    return valid.repeat_interleave(len(CONDITIONS))


class Intervention:
    def __init__(self, env, r, host, amount=0.60):
        from hoi1_learning._digit_target import DigitTarget

        self.targets = [DigitTarget(env, v) for v in ("digits", "arms")]
        n = len(CONDITIONS)
        index = torch.arange(len(host), device=host.device) % n
        (self.motor,) = env.action_manager.action_managers
        for k in ["delay", "alpha"]:
            x = getattr(self.motor, k)
            x.copy_(x[::n].clone().repeat_interleave(n, dim=0))
        self.active = r.active[host].float()
        self.onset = r.onset[host]
        self.event = r.event[host]
        if not 0.0 <= amount <= 1.0:
            raise ValueError("Diagnostic blend must be in [0,1]")
        self.amount = amount
        self.enabled = [((index == j) | (index == 3)).float() for j in (1, 2)]
        if SERVO:
            from reach_probe import WristServo

            self.servo = WristServo(env.command_manager, self.targets[1], self.active)
            self.enabled[0] = (index == 3).float()
            self.enabled[1] = torch.zeros_like(self.enabled[0])
            self.gains = 0.25 * (index == 1) + 0.65 * ((index == 2) | (index == 3))
        self.n = n

    def apply(self, td, step):
        a = td["action"]
        if step == 0:
            torch.testing.assert_close(
                a, a[:: self.n].repeat_interleave(self.n, 0), atol=2e-4, rtol=1e-5
            )
        # 800 to 200 ms before first reference activity, release gradually
        # between +400 and +1000 ms relative to the demonstrated loaded pose.
        u = torch.minimum(
            (step - self.onset + 40) / 30.0, (self.event + 50 - step) / 30.0
        ).clamp(0, 1)
        if step == 0:
            u.zero_()
        u = u.square() * (3 - 2 * u)
        for target, enabled in zip(self.targets, self.enabled):
            b = target(a)
            gain = (
                self.amount
                * (u * enabled)[:, None]
                * self.active.repeat_interleave(len(target.action) // 2, dim=-1)
            )
            a[:, target.action] = torch.lerp(a[:, target.action], b, gain)
        if SERVO:
            self.servo(a, self.gains * u)
        return td
