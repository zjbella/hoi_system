"""The within-task negative control must neither move outcomes nor mix tasks."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from consequences import errors, pairing

x = np.zeros((6, 8))
x[:, 0] = [0.0, 1.0, 2.0, 100.0, 101.0, 102.0]
x[:, 6] = np.arange(6)
y = x.copy()
y[2] = np.nan
q = pairing(x, y, np.arange(6) != 2, np.repeat([1, 7], 3), 3)
assert q["translation_cm"]["error"] == 0.0
np.testing.assert_allclose(q["translation_cm"]["other"], 130.0)
assert q["held_cm"]["other_minus_own"]["families"] == 2
p = np.zeros((1, 6))
p[0, 3] = np.pi
assert errors(p, -p)["rotation_deg"][0] < 1e-9
print("PASS within-task swaps, censored events and SO(3) wraparound.")
