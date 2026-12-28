"""Verify that rollout labels and candidate ordering cannot affect inference."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate import load, posterior
from outcomes import read
from payload import forecast_loads
from rank_preview import rerank

root = Path(sys.argv[1])
torch.set_num_threads(2)
base = load(root / "updated/effects.pt")
p = read(root / "test/pool.npz")
selected = read(root / "test/choices.npz")
n = len(selected["pick"])
keys = (
    "task",
    "clock",
    "mass_ratio",
    "center",
    "arm",
    "detail",
    "path",
    "miss",
    "penetration",
)
x = {key: p[key][: n * 4] for key in keys}
y = posterior(x, base, n)
np.testing.assert_allclose(selected["prob"][:, 1], y["prob"], atol=1e-6)
swapped = [3, 1, 0, 2]
ids = np.arange(n * 4).reshape(-1, 4)[:, swapped].flatten()
xp = {k: v[ids] for k, v in x.items()}
xp.update(
    host=np.zeros(n * 4), settled_joint=np.ones(n * 4), goal_id=np.full(n * 4, 555)
)
np.testing.assert_allclose(
    posterior(xp, base, n)["prob"], y["prob"][:, swapped], atol=1e-6
)
test = forecast_loads({k: v[:6] for k, v in x.items()}, base)
assert test["load_success_prob"].shape == (6, 6, 6)
np.testing.assert_array_equal(
    rerank(np.array([[0.6, 0.3, 0.1]]), np.array([[False, True, True]]), 2), [1]
)
np.testing.assert_array_equal(
    rerank(np.array([[0.6, 0.3, 0.1]]), np.array([[False, False, True]]), 2), [0]
)
print("PASS precommitted score, ordering, no labels, payload grid, shortlist")
