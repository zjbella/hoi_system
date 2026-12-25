"""Calibrate success-only optimistic proposals using all physical trials."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from support_estimate import annotate, estimate, features, ridge, targets

n = 400
rng = np.random.default_rng(41)
tasks = np.zeros((n, 154), "f")
tasks[:, -7] = rng.uniform(0.15, 0.5, n)
pr = rng.uniform(0.02, 0.98, n)
events = np.column_stack((pr, 1 - pr))
mass = np.ones(n, "f")
out = np.zeros((n, 3, 8), "f")
x = features(tasks, mass, events, out)
# Include zero height for a complete miss. No unavailable displacement targets.
hit = rng.random(n) < pr
t = targets({"requested_held_lift": tasks[:, -7] * hit, "loaded_seconds": hit * 6.0})
assert (t[:, 1] == hit * 3).all()
model = ridge(x, t)
model.update(actor="abc", events=["hit", "miss"])
q = estimate(x, model)
assert np.mean(np.abs(q[:, 0] - tasks[:, -7] * pr)) < 0.035
assert (q >= 0).all() and (q[:, 1] <= 3).all()
p = {
    "policy": "abc",
    "event_names": list(model["events"]),
    "task": tasks,
    "mass_ratio": mass,
    "events": events,
    "effects": out,
    "proposal": np.arange(n),
}
annotate(p, model)
assert np.array_equal(p["proposal"], np.arange(n))
np.testing.assert_allclose(q[:, 0], p["expected_held_m"])
p["policy"] = "different"
try:
    annotate(p, model)
except ValueError:
    pass
else:
    raise AssertionError
print(
    "PASS failed trials, expected support, units, policy binding and immutable decisions."
)
