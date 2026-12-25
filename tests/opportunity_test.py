"""Top-1, better in-pool, other set only and completely missed are disjoint."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from trial_report import limits

ids = np.arange(16).reshape(4, 4)
allowed = np.ones_like(ids, dtype=bool)
allowed[2, 2:] = False
a = {
    "methods": np.array(["response", "updated"]),
    "union_valid": allowed.ravel(),
    "updated_valid": allowed[:, 2:].ravel(),
    "updated_abstain": ~allowed[:, 2:].any(1),
}
chosen = ids[:, 2]
y = np.zeros(16, dtype=bool)
y[[2, 7, 8, 10]] = True
metric = {k: y for k in ("contact", "joint", "stable", "first_joint", "quiet_end")}
z = limits(a, metric, ids, np.ones(4, bool), {"updated_effects": chosen})
assert z["stable"] == {"selected": 1, "other_own": 1, "other_pool_only": 1, "none_observed": 1}
assert z["abstain"] == 1 and z["gates"]["through_all_checks"] == 1
print(
    "PASS censored top-1, abstentions, alternate choices and complete failure decomposition."
)
