"""Paired 45+45 geometric ablation. Run after generating both sets of batches."""

import json
from pathlib import Path

import numpy as np

outputs = Path(__file__).resolve().parents[1] / "outputs"
summary = {}
for prefix, reference in (
    ("base_raw", "hand_partial"),
    ("base_clean", "hand_clearance"),
    ("base_projected", "hand_projected"),
):
    differences = []
    for path in sorted((outputs / reference).glob("batch_*.npz")):
        with np.load(path) as x, np.load(outputs / prefix / path.name) as y:
            for field in ("host", "donor", "active", "center"):
                np.testing.assert_array_equal(x[field], y[field])
            for field in ("frozen", "masked"):
                differences.append(float(np.abs(x[field] - y[field]).max()))
    assert len(differences) == 18 and max(differences) < 1e-4, differences
    summary[prefix] = {"max_control_change": max(differences)}

    def load(folder, cross):
        rows = json.loads((outputs / folder / "overlap.json").read_text())
        part = {
            (r["host"], r["donor"]): r
            for r in rows
            if (r["host"] != r["donor"]) == cross
        }
        assert len(part) == 45
        return part

    for cross in (False, True):
        base = load(prefix, cross)
        adapted = load(reference, cross)
        assert base.keys() == adapted.keys()
        result = {}
        for label, rule in [
            ("in_region", lambda r: r["hit"]),
            ("screened", lambda r: r["hit"] and r["depth_mm"] <= 3),
        ]:
            a = {k for k in base if rule(base[k])}
            b = {k for k in adapted if rule(adapted[k])}
            result[label] = {
                "base": len(a),
                "adapted": len(b),
                "gained": len(b - a),
                "lost": len(a - b),
            }
        summary[prefix]["cross" if cross else "self"] = result
print(json.dumps(summary, indent=2))
(outputs / "base_projected" / "ablation.json").write_text(json.dumps(summary, indent=2))
