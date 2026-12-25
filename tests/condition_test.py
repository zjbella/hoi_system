"""Zero first output shift while permitting future policy gradients."""

import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from open_condition import PREFIX, initialize

torch.manual_seed(42)
m = nn.Sequential(nn.Linear(114, 128), nn.LayerNorm(128), nn.Mish())
z = m(torch.zeros(17, 114)).detach()
x = torch.randn(17, 114)
d = {PREFIX + k: v for k, v in m.state_dict().items()}
s = {k: d for k in ("encoder_condition", "teacher_obs", "student_obs")}
stat = initialize(s)
torch.testing.assert_close(z, m(x))
opt = torch.optim.Adam(m.parameters(), lr=0.001)
loss = (m(x) * torch.randn_like(z)).mean()
loss.backward()
assert m[1].weight.grad.abs().sum() > 0
opt.step()
assert (m(x)[0] - m(x)[1]).abs().max() > 1e-4
opt.zero_grad()
m(x).square().mean().backward()
assert m[0].weight.grad.abs().sum() > 0
print("PASS unmasked policy parity, learnable LayerNorm gate and upstream gradients.")
