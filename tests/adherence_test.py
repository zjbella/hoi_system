"""Time and force cannot depend on proximity to either requested patch."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from adherence import patches, preference

f = np.zeros((30, 4, 2, 6))
p = np.full((*f.shape, 3), np.nan)
c = np.zeros((4, 2, 3))
c[1, :, 1] = 0.14
for i in [0, 1, 2, 3]:
    # A false miss at the end of an episode cannot be scored.
    f[1:4, i, :, 1] = 2
    p[1:4, i, :, 1] = c[0]
    f[13:18, i, :, 0] = 5
    p[13:18, i, :, 0] = c[i]
    # Heavier later grasps do not displace the first.
    f[22:, i, :, 0] = 10
    p[22:, i, :, 0] = c[0]
z = {
    "force": f,
    "patch": p,
    "length": np.array([30, 30, 14, 30]),
    "clock": np.full(4, 24),
}
start, hit, x = patches(z, False)
assert hit.all() and not x.any()
start, hit, x = patches(z, True)
assert np.all(start[hit] == 14) and hit.tolist() == [True, True, False, True]
np.testing.assert_allclose(x[hit], c[hit], atol=1e-6)
a = np.array([0])
fa = np.array([10])
for j in (1, 3):
    q, gain, valid = preference(c, x, hit, a, a + j, fa)
    assert valid[0] and q["both_margin_2cm"] == int(j == 1)
    np.testing.assert_allclose(gain, 1.0 if j == 1 else 0.0, atol=1e-6)
print(
    "PASS target-independent tactile comparison, sham condition and early termination."
)
