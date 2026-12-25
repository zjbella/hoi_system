"""Export successful generated *requests* for PPO resampling, never past actions.

The input may contain repeated host/lane pairs across mass and goal conditions.
Use explicit row IDs and prefer clean first contacts. No held-out family updates.
"""

import argparse
from pathlib import Path

import numpy as np
from outcomes import audit, read


def balance(host, task, good, matched, quality):
    """Equal start weight, equal weight per available goal, quality within a goal.

    Never let an easy horizontal success suppress a useful lifting example
    from the same start. Mass is randomized in Student3, not replayed exactly.
    """
    _, group = np.unique(np.stack((host, task), 1), axis=0, return_inverse=True)
    group = group.reshape(-1)
    level = np.where(good, matched, -1)
    best = np.full(len(host), -1)
    np.maximum.at(best, group, level)
    ok = good & (level == best[group])
    ix = np.flatnonzero(ok)
    h = host[ix]
    g = group[ix]
    weight = quality[ix] / np.bincount(g, weights=quality[ix])[g]
    weight = weight / np.bincount(h, weights=weight)[h]
    return ix, weight.astype("f")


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
    goal = p.get("goal_id", np.zeros_like(p["host"]))
    first = y["first_region"].astype("i4") + y.get("settled_request", 0)
    ix, weight = balance(p["host"], goal, good, first, quality)
    h = p["host"][ix]
    return {
        "row": ix,
        "host": h,
        "lane": p["lane"][ix],
        "weight": weight,
        "goal_id": goal[ix],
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
