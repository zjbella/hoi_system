"""Pre-registered selectors cannot see executed outcomes."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from payload import RATIOS, K, choices

n = 3
p = np.zeros((n, len(RATIOS), 2, K), dtype="f")
p[..., 0] = 0.8
p[..., 1] = 0.2
p[:, -1, :, 0] = 0.2
p[:, -1, :, 1] = 0.8
labels = ["supported_lift", "end_supported", "stable", "fall", "tipped"]
v = np.zeros((*p.shape, len(labels)), dtype="f")
v[..., 0, 0] = 0.5
v[..., 2, 0] = 1.0  # rejected by geometry
v[..., -1, 1, 1, 0] = 0.8
a = choices(p, v, labels)
assert (a["fixed"] == 0).all()
assert (a["rerank"][:, -1] == 1).all()
assert (a["regenerate"][:, -1] == K + 1).all()
assert (a["support"][:, -1] == K + 1).all()
assert (a["support"][:, :-1] == K).all()
print("PASS same cue, mass-aware reselection, load-specific utility and validity.")
