"""Bounded local Cartesian corrections at singular and regular poses."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from reach_probe import correct, groups

torch.manual_seed(5)
a = torch.randn(10, 7, 3)
h = groups(a)
torch.testing.assert_close(h[:, 0], a[:, 0])
torch.testing.assert_close(h[:, 1], a[:, 1:3].mean(1))
torch.testing.assert_close(h[:, 2], a[:, 3:].mean(1))
J = torch.randn(10, 3, 3, 7)
e = torch.randn(10, 3, 3) * 0.01
J[1].zero_()
d = correct(J, e)
res = (J @ d[:, None, :, None]).squeeze(-1)
assert (e - res).flatten(1).norm(dim=1).le(e.flatten(1).norm(dim=1) + 1e-6).all()
assert torch.count_nonzero(d[1]) == 0
assert correct(J, e * 500).abs().max() <= 0.15001
print(
    "PASS wrist / digit pooling and bounded damped Jacobian correction including singular poses."
)
