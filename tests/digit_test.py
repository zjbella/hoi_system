"""Ensure digit labels are targets only, independent of recorded action and ordering."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/hoi1_learning"))
from _digit_target import DIGITS, DigitTarget

torch.manual_seed(0)
ref_names = list(DIGITS)[::-1] + ["elbow"]
drivers = ["elbow", *DIGITS[::2], *DIGITS[1::2]]
n = 4
q = torch.randn(10, len(ref_names))
motor = SimpleNamespace(
    joint_names=drivers,
    default_joint_pos=torch.randn(n, 13),
    action_scaling=torch.linspace(0.3, 0.8, 13),
)
env = SimpleNamespace(
    action_spec=torch.empty(n, 13),
    action_manager=SimpleNamespace(action_managers=[motor]),
    command_manager=SimpleNamespace(
        motion=SimpleNamespace(joint_names=ref_names, joint_pos=q),
        _future_frame_idx=torch.arange(n)[:, None] + torch.tensor([1, 2, 4, 6])[None],
    ),
)
t = DigitTarget(env)
a = torch.randn(n, 13)
u = t(a)
assert torch.equal(u, t(-a + 1))
m = motor.default_joint_pos[:, t.action] + t.scale * u
torch.testing.assert_close(m, q[2 : 2 + n, t.ref])
r = torch.randn(n * 2, 13, requires_grad=True)
valid = torch.ones(n, 1)
valid[1] = 0
goal = torch.cat([u, u + 1000])
loss = t.loss(r, goal, valid)
loss.backward()
assert torch.count_nonzero(r.grad[n:]) == 0
assert torch.count_nonzero(r.grad[1]) == 0
assert torch.count_nonzero(r.grad[:, 0]) == 0
assert torch.count_nonzero(r.grad[0]) == 12
print(
    "PASS remapped indices, target independent of action, actuator inverse, mirrored/reset loss masks."
)

# Positional targets for a second matched teacher-only intervention.
from _digit_target import ARMS

all_names = [*ARMS, *DIGITS, "waist"]
motor.joint_names = all_names
motor.action_scaling = torch.full((len(all_names),), 0.45)
motor.default_joint_pos = torch.randn(n, len(all_names))
env.action_spec = torch.empty(n, len(all_names))
env.command_manager.motion.joint_names = all_names[::-1]
env.command_manager.motion.joint_pos = torch.randn(10, len(all_names))
for subset, count in [("arms", 14), ("digits", 12), ("all", 26)]:
    t = DigitTarget(env, subset)
    assert len(t.action) == count
    generated = t(env.action_spec)
    value = motor.default_joint_pos[:, t.action] + t.scale * generated
    torch.testing.assert_close(
        value, env.command_manager.motion.joint_pos[2 : 2 + n, t.ref]
    )
