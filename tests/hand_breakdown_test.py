"""Geometric decompositions should be invariant to a common global pose."""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hand_breakdown import apportion, chain, link, rebuild, swap

rng = np.random.default_rng(2)
q = Rotation.random(48, random_state=rng)
a = rng.normal(size=(12, 67))
a[:, 3:7] = q[:12].as_quat()[:, [3, 0, 1, 2]]
a[:, 63:67] = q[12:24].as_quat()[:, [3, 0, 1, 2]]
p = rng.normal(size=(12, 2, 3))
rot = q[24:].as_matrix().reshape(12, 2, 3, 3)
f = rng.normal(size=(12, 2, 6, 3))
base = (p, rot, f)
np.testing.assert_allclose(link(chain(base, a)), rebuild(base), atol=1e-5)
b = (p + 0.5, rot, f)
loss = {
    j: np.linalg.norm(swap(base, b, j) - rebuild(b), axis=-1).mean() for j in range(8)
}
np.testing.assert_allclose(
    list(apportion(loss).values()), [0.5 * np.sqrt(3), 0, 0], atol=1e-5
)
# Changing local articulation does not rotate the wrist frame.
b = (p, rot, f + 0.1)
loss = {
    j: np.linalg.norm(swap(base, b, j) - rebuild(b), axis=-1).mean() for j in range(8)
}
np.testing.assert_allclose(
    list(apportion(loss).values()), [0, 0, 0.1 * np.sqrt(3)], atol=1e-5
)
print("PASS aligned hand geometry, body-chain reconstruction and additive attribution.")
