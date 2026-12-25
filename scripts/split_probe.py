"""Split the paired, single-hand teacher-only motor interventions without sampling."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from grasp_audit import evaluate, load, read
from hand_breakdown import compute
from motor_probe import CONDITIONS


def split(d):
    torch.set_num_threads(1)
    first = read(d / "first.npz")
    trace = read(d / "native.trace.npz")
    env = load()
    n = len(CONDITIONS)
    np.testing.assert_allclose(
        trace["state"][0], trace["state"][0, ::n].repeat(n, 0), atol=2e-4
    )
    for k in ["host", "limit", "start_frame"]:
        np.testing.assert_array_equal(first[k], np.repeat(first[k][::n], n))
    np.testing.assert_allclose(
        trace["goal"], trace["goal"][::n].repeat(n, 0), atol=2e-4
    )
    summary = {}
    for i, name in enumerate(CONDITIONS):
        sub = d / name
        sub.mkdir(exist_ok=True)
        out = {}
        for k, v in trace.items():
            if k in ("state", "force", "patch"):
                out[k] = v[:, i::n]
            elif k == "names":
                out[k] = v
            else:
                out[k] = v[i::n]
        data = {k: v[i::n] for k, v in first.items()}
        assert (data["host"] == out["host"]).all()
        np.savez_compressed(sub / "first.npz", **data)
        np.savez_compressed(sub / "native.trace.npz", **out)
        evaluate(sub, env)
        compute(sub, env, onset=True)
        hand = json.loads((sub / "hand_onset.json").read_text())["groups"]["single"]
        grip = json.loads((sub / "grip.json").read_text())["single"]
        summary[name] = {
            k: grip[k]
            for k in [
                "n",
                "move",
                "goal",
                "recovered_pinch",
                "actor_together",
                "actor_opposed",
                "actor_pinch",
            ]
        }
        summary[name].update(
            onset_cm=hand["errors_cm"]["0"],
            wrist_error_cm=hand["wrist_error_cm"],
            wrist_error_deg=hand["wrist_error_deg"],
            exposure=hand["observed"],
            survive=int(data["success"].sum()),
            timeout=int(data["timeout"].sum()),
        )
    (d / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("d", type=Path)
    split(parser.parse_args().d)
