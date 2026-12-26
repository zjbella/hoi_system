"""Export external deployment inputs without labels, motion IDs, or test outcomes."""

from pathlib import Path
import sys
import numpy as np


def export(directory):
    p = np.load(directory / "test/pool.npz")
    ids = np.flatnonzero(p["lane"] == 0)
    data = {
        k.removeprefix("reset_"): p[k][ids] for k in p.files if k.startswith("reset_")
    }
    data.update(
        goal_pos_w=p["goal"][ids],
        goal_quat_w=p["quat"][ids],
        clock=p["clock"][ids],
        mass_kg=p["mass_ratio"][ids] * np.float32(1.26648605),
    )
    np.savez(directory / "external.npz", **data)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
