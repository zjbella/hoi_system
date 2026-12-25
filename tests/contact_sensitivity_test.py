"""A distal brush, regrasp, post-episode or unilateral contact must not pass."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from contact_sensitivity import metrics

force = np.zeros((42, 7, 12), "f")
patch = np.zeros((*force.shape, 3), "f")
center = np.zeros((7, 2, 3), "f")
clock = np.full(7, 15)
end = np.full(7, 42)
force[4:7, 0] = 6
patch[:, 0, :, 0] = 0.04
force[:2, 1] = 6
force[:10, 2, :6] = 6
force[:4, 3] = 6  # clock-11 excluded
force[4:14, 4, 0:2] = 6  # two thumb links, still just one digit
force[4:14, 4, 6:8] = 6
force[36:, 5] = 6  # late
force[5:, 6] = 6
end[6] = 5
result = metrics(patch, force, center, clock, end)
np.testing.assert_array_equal(result["timed_8cm_1N"], [1, 0, 0, 0, 1, 0, 0])
np.testing.assert_array_equal(result["timed_3cm_1N"], [0, 0, 0, 0, 1, 0, 0])
np.testing.assert_array_equal(result["two_digits_each"], [1, 0, 0, 0, 0, 0, 0])
np.testing.assert_array_equal(result["timed_8cm_200ms"], [0, 0, 0, 0, 1, 0, 0])
print(
    "PASS timed patch radius, grouped thumb links, unilateral, duration and terminal masks."
)
