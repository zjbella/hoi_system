"""Replay the same proposed command while conditioning the actor on the new goal."""

import argparse
from pathlib import Path

import numpy as np
from feedback_cycle import digest
from hindsight import relabel
from outcomes import audit, read


def prepare(root):
    d = root / "train"
    for line in (d / "precommit.sha256").read_text().splitlines():
        sha, file = line.split()
        if digest(d / file) != sha:
            raise ValueError("Training requests changed")
    if (d / "wrist_physics_errors.log").stat().st_size:
        raise ValueError("Physics capacity error")
    p, y = read(d / "pool.npz"), read(d / "wrist.npz")
    audit(p, y)
    with np.load(d / "wrist.trace.npz") as tape:
        data = relabel(p, y, tape)
    rows = data["rows"]
    new = {k: (v[rows] if v.ndim else v) for k, v in p.items()}
    new.update(
        goal=data["achieved"][:, :3],
        quat=data["achieved"][:, 3:],
        task=data["task"],
        lane=np.zeros_like(rows),
        case=np.arange(len(rows)),
        source_row=rows,
    )
    out = root / "verify"
    out.mkdir()
    np.savez(out / "pool.npz", **new)
    np.savez(out / "candidate.npz", **data)
    (out / "precommit.sha256").write_text(
        "".join(
            digest(out / f) + "  " + f + "\n" for f in ("pool.npz", "candidate.npz")
        )
    )
    print(
        "Replay",
        len(rows),
        "requests on achieved goals",
        np.unique(data["kind"], return_counts=True),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root)
