"""Lift a 21D arm checkpoint to a new width, optionally removing both elbow targets."""

import sys
from pathlib import Path

import torch


def expand(ckpt, extra=48, wrist_only=False):
    assert extra in ((0, 12) if wrist_only else (12, 48))
    # Layout: hand bits/regions + time, left wrist/elbow, right wrist/elbow.
    # Remove six columns, including their normalization statistics.
    keep = [*range(12), 15, 16, 17] if wrist_only else list(range(21))
    state = ckpt["policy"]
    assert state["in_keys"].index("mode") == 5 and not state["obs_transforms"]
    for suffix, val in [("sum", 0.0), ("ssq", 0.09)]:
        key = "module.5.module." + suffix
        old = state["preproc"][key]
        assert old.shape == (21,)
        state["preproc"][key] = torch.cat((old[keep], old.new_full((extra,), val)))
    # All three state_dict entries point to the same encoder at runtime.
    for name in ("encoder_condition", "student_obs", "teacher_obs"):
        target = state[name]
        (key,) = [
            k for k, v in target.items() if torch.is_tensor(v) and v.shape == (128, 21)
        ]
        w = target[key]
        target[key] = torch.nn.functional.pad(w[:, keep], (0, extra))
        x = torch.randn(128, len(keep) + extra)
        baseline = torch.zeros(128, 21)
        baseline[:, keep] = x[:, : len(keep)]
        torch.testing.assert_close(
            x @ target[key].T, baseline @ w.T, atol=1e-5, rtol=1e-5
        )
    return ckpt


if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:3])
    extra = int(sys.argv[3]) if len(sys.argv) > 3 else 48
    assert src.resolve() != dst.resolve()
    wrist_only = "--wrists" in sys.argv[4:]
    c = expand(
        torch.load(src, weights_only=False, map_location="cpu"), extra, wrist_only
    )
    torch.save(c, dst.with_suffix(".tmp"))
    dst.with_suffix(".tmp").replace(dst)
    print(
        f"Converted 21 to {(15 if wrist_only else 21) + extra} inputs (wrist_only={wrist_only})"
    )
