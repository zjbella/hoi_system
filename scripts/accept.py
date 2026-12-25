"""Export successful generated *requests* for PPO resampling, never past actions.

The input may contain repeated host/lane pairs across mass and goal conditions.
Use explicit row IDs and prefer clean first contacts. No held-out family updates.
"""

import argparse
from pathlib import Path

import numpy as np
from outcomes import audit, read


def accepted(p, y):
    audit(p, y)
    training = (p["split"] == 0) & (p["host"] // 5 % 5 > 1)
    generated = (p["lane"] >= 2) if "donor" in p else np.ones_like(training)
    ok = (
        training
        & generated
        & ~y["fall"]
        & y["contact"]
        & (p["miss"] <= 0.06)
        & (p["penetration"] <= 0.035)
    )
    useful = y["joint"] | y["partial"] | y.get("supported_lift", y["height_only"])
    good = ok & useful
    if "lost_lift" in y:
        good &= ~y["lost_lift"]
    # Approximate successes are welcome. A later correction does not displace
    # an equally successful correct first grip from the same setup.
    first = y["first_region"] & good
    known = np.bincount(p["host"][first], minlength=int(p["host"].max()) + 1)
    good &= first | (known[p["host"]] == 0)
    ix = np.where(good)[0]
    quality = (
        0.35
        + 0.4 * y["aligned"]
        + 1.0 * y["joint"]
        + 0.7 * y["stable"]
        + 0.4 * y["partial"]
        + 0.3 * y["height_only"]
        + 0.45 * y["end_stable"]
        + 0.45 * y.get("retained_lift", 0.0)
    ) * (0.4 + 0.6 * y["first_region"])
    h = p["host"][ix]
    group = np.bincount(h, weights=quality[ix])
    return {
        "row": ix,
        "host": h,
        "lane": p["lane"][ix],
        "weight": (quality[ix] / group[h]).astype("f"),
        "feedback_profile": y["physics"],
        "source_actor": y["checkpoint"],
    }


def main(d, out, actor):
    if (d / (actor + "_physics_errors.log")).stat().st_size:
        raise ValueError("Ineligible run with dropped contacts")
    p = read(d / "pool.npz")
    y = read(d / (actor + ".npz"))
    data = accepted(p, y)
    ix = data["row"]
    print(
        "Train-only replay",
        len(ix),
        "rows across",
        len(np.unique(data["host"])),
        "starts. First grips",
        y["first_region"][ix].sum(),
        "partial",
        y["partial"][ix].sum(),
        "joint",
        y["joint"][ix].sum(),
    )
    if not len(ix):
        raise ValueError(
            "No successful training requests available. Do not substitute failed requests."
        )
    out.mkdir(exist_ok=True, parents=True)
    pool = out / "pool.npz"
    if not pool.exists():
        pool.symlink_to((d / "pool.npz").resolve())
    if not pool.samefile(d / "pool.npz"):
        raise ValueError("Existing replay source differs")
    np.savez(out / "feedback.tmp.npz", **data)
    (out / "feedback.tmp.npz").replace(out / "feedback.npz")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("source", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--actor", default="student2")
    args = a.parse_args()
    main(args.source, args.out, args.actor)
