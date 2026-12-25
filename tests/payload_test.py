"""Pre-registered selectors cannot see executed outcomes."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from payload import RATIOS, K, calibration, choices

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


true = p[:, :, 0] > 0.5
source = np.arange(n) * 5
ok = calibration(true, true.astype("f"), source)
assert ok["ordered"] == 1.0 and ok["brier"] == 0 and ok["reduction"]["lo"] > 0
blind = calibration(true, np.ones_like(true, dtype="f") * 0.5, source)
assert blind["ordered"] == 0.5 and blind["reduction"]["delta"] == 0
assert calibration(true, np.logical_not(true).astype("f"), source)["ordered"] == 0
assert calibration(true & False, true.astype("f"), source)["ordered"] is None
print("PASS matched payload calibration, sign and tie checks")
