"""Strictly merge paired generation shards. No silent fallback to partial output."""

import numpy as np


def load_pairs(folder, reconstruction):
    files = sorted(folder.glob("batch_*.npz"))
    if not files:
        raise FileNotFoundError(folder)
    shards = [dict(np.load(f, allow_pickle=False)) for f in files]
    for k in ("motion_sha", "bank_sha"):
        if any(s[k] != shards[0][k] for s in shards):
            raise ValueError(f"Mixed {k}")
    if shards[0]["motion_sha"] != reconstruction["motion_sha256"]:
        raise ValueError("Motion mismatch")
    z = {
        k: np.concatenate([s[k] for s in shards])
        for k, v in shards[0].items()
        if v.ndim
    }
    family = np.array([s.rsplit("_v", 1)[0] for s in reconstruction["motion_names"]])
    held = np.isin(family, np.unique(family)[::5])
    rows = np.arange(len(family)) if folder.name == "stance" else np.flatnonzero(held)
    if not np.array_equal(z["host"], np.repeat(rows, 2)):
        raise ValueError("Incomplete or duplicate host pairs")
    if not np.array_equal(z["donor"][::2], rows) or not np.all(
        family[rows] != family[z["donor"][1::2]]
    ):
        raise ValueError("Unexpected pair IDs")
    if not np.array_equal(z["held"], held[z["host"]]):
        raise ValueError("Split mismatch")
    if not np.isfinite(z["path"]).all() or not np.isfinite(z["final"]).all():
        raise ValueError("Nonfinite samples")
    return {
        **z,
        "motion_sha": shards[0]["motion_sha"],
        "bank_sha": shards[0]["bank_sha"],
    }


def export_guides(z, path):
    """Executor sees only the two hand centroids of passing clips in the training split."""
    keep = z["valid"] & ~z["held"]
    arrays = {
        k: z[k][keep] for k in ("host", "donor", "event", "active", "center", "path")
    }
    np.savez_compressed(
        path, **arrays, bank_sha=z["bank_sha"], motion_sha=z["motion_sha"]
    )
    print(
        "Exported guides",
        len(arrays["host"]),
        "self",
        int((arrays["host"] == arrays["donor"]).sum()),
    )
