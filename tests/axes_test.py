"""Rollout identity and object-frame consistency for conditional forecasts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
from effect_flow import conditioning, six, transform
from outcomes import axes, context_features, reframe_effects
from scipy.spatial.transform import Rotation


def check():
    r = np.random.default_rng(4)
    n = 13
    # Label vectors must rotate with the state and command. Rotation matrices
    # are active rotations. Rows of translation vectors right-multiply b.
    yaw = (
        Rotation.from_euler("z", np.arange(n)[:, None] % 4 * np.pi / 2)
        .as_matrix()
        .astype("f")
    )
    t = np.zeros((n, 154), "f")
    t[:, 53:56] = r.normal(size=(n, 3))
    t[:, 56:62] = six(Rotation.random(n, random_state=r).as_matrix())
    t[:, 133:139] = six(Rotation.from_euler("z", r.normal(size=(n, 1))).as_matrix())
    t[:, -6:] = six(Rotation.random(n, random_state=r).as_matrix())
    t[:, -9:-6] = r.normal(size=(n, 3))
    e = r.normal(size=(n, 3, 8)).astype("f")
    x = reframe_effects(e, axes(t))
    y = t.copy()
    y[:, 53:56] = np.einsum("bi,bij->bj", t[:, 53:56], yaw)
    z = reframe_effects(e, yaw)
    np.testing.assert_allclose(x, reframe_effects(z, axes(y)), atol=2e-6)
    np.testing.assert_allclose(
        e, reframe_effects(x, axes(t).transpose(0, 2, 1)), atol=2e-6
    )
    np.testing.assert_allclose(e[:, :, 6:], x[:, :, 6:])
    sample = r.normal(size=(n, 13, 71)).astype("f")
    for i in (56, 65):
        sample[..., i : i + 6] = six(
            Rotation.random(n * 13, random_state=r).as_matrix().reshape(n, 13, 3, 3)
        )
    np.testing.assert_allclose(
        sample, transform(transform(sample, yaw), yaw.transpose(0, 2, 1)), atol=2e-6
    )
    # Removed inputs cannot leak through a second or derived field.
    p = {"task": t, "mass_ratio": np.ones(n, "f"), "clock": np.full(n, 165)}
    c = conditioning(p, "no_goal")
    z = t.copy()
    z[:, -9:] = r.normal(size=(n, 9))
    for before, after in zip(c, conditioning({**p, "task": z}, "no_goal")):
        np.testing.assert_array_equal(before, after)
    for before, after in zip(
        conditioning(p, "no_mass"),
        conditioning({**p, "mass_ratio": np.full(n, 1.6)}, "no_mass"),
    ):
        np.testing.assert_array_equal(before, after)
    assert context_features(p).shape[0] == n
    print("PASS symmetric table axes, effect inversion and conditional controls.")


if __name__ == "__main__":
    check()
