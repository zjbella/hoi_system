"""Select before simulation. No reference ID, checkpoint rehearsal or rollout labels needed."""

import argparse
from pathlib import Path
import numpy as np
import torch
from deploy import task, select


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("directory", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--actor", default="wrist")
    ap.add_argument("--seed", type=int, default=911)
    args = ap.parse_args()
    z = np.load(args.input)
    c = task(z)
    assert np.isfinite(c).all()
    for name in ("goal_quat_w", "object_quat_w", "root_quat_w"):
        np.testing.assert_allclose(np.linalg.norm(z[name], axis=-1), 1, atol=1e-4)

    def read(k):
        return torch.load(
            args.directory / (k + ".pt"), map_location="cpu", weights_only=True
        )

    score = read(args.actor + "_score")
    chosen = select(
        c,
        read("flow"),
        score,
        np.load("configs/links.npz"),
        8,
        args.seed,
        support=read("support"),
    )
    chosen["proposal"] = chosen.pop("lane")
    # The Isaac environment requires a valid metadata slot; use the same placeholder for all rows.
    chosen.update(
        host=np.zeros(len(c), dtype=np.int64),
        lane=np.zeros(len(c), dtype=np.int64),
        goal=z["goal_pos_w"],
        quat=z["goal_quat_w"],
        policy=np.array(score["actor"]),
    )
    for k in (
        "root_pos_w",
        "root_quat_w",
        "joint_pos",
        "joint_vel",
        "root_lin_vel_w",
        "root_ang_vel_w",
        "object_pos_w",
        "object_quat_w",
        "object_lin_vel_w",
        "object_ang_vel_w",
    ):
        chosen["reset_" + k] = z[k]
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "pool.npz", **chosen)
    print("selected before simulation", chosen["proposal"])


if __name__ == "__main__":
    main()
