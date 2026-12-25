"""Test that both widths produce matching actions on shared *live* observations.

This is deliberately done in float32 on CPU. Independent simulator paths can
diverge from a tiny GPU rounding error even before the first policy update.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from export_student import controller


def transfer(source, dest, directory, report):
    x = np.load(directory / "student2.reset.npz")
    pool = np.load(directory / "pool.npz")
    if int(x["step"]) != 1:
        raise ValueError("Need a non-placeholder observation at the first live step")
    results = {}

    def t(v):
        return torch.from_numpy(v)

    m = controller(source)
    wide = controller(dest)
    assert m.mode_dim == 33 and wide.mode_dim == 195
    inputs = [
        t(x[key])
        for key in ("proprio", "extero", "longterm", "mode", "adapt_hx", "is_init")
    ]
    hand = [t(pool[k]) for k in ("active", "center", "detail")]
    tick = x["mode"][:, 8] * 50
    compressed = m.hand_command(*hand, t(tick))
    torch.testing.assert_close(compressed, inputs[3], atol=1e-5, rtol=1e-5)
    expanded = wide.hand_command(*hand, t(tick))
    for name, mode in (("actual", True), ("disabled", False)):
        a = inputs.copy()
        b = inputs.copy()
        b[3] = expanded
        if not mode:
            a[3] = a[3] * 0
            b[3] = b[3] * 0
        for k, (y, z) in enumerate(zip(m(*a), wide(*b))):
            torch.testing.assert_close(y, z, atol=1e-5, rtol=1e-5)
            results[name + ("_hidden" if k else "_action")] = float((y - z).abs().max())
    results["n"] = len(tick)
    results["unique_commands"] = len(np.unique(x["mode"], axis=0))
    assert results["unique_commands"] > 10
    results["change_without_mode"] = float(
        np.linalg.norm(x["action"] - x["without_mode"], axis=-1).mean()
    )
    results["change_without_goal"] = float(
        np.linalg.norm(x["action"] - x["without_longterm"], axis=-1).mean()
    )
    report.write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("source", "dest", "directory", "report"):
        p.add_argument(arg, type=Path)
    torch.set_num_threads(2)
    transfer(**vars(p.parse_args()))
