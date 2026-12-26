"""Read the precommitted choices. Oracle is reported as a retrospective upper bound."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from feedback_cycle import K, digest
from outcomes import audit, read


def report(root):
    d = root / "test"
    for line in (d / "precommit.sha256").read_text().splitlines():
        sha, path = line.split()
        assert sha == digest(d / path)
    p, y, b = [read(d / f"{k}.npz") for k in ("pool", "wrist", "decisions")]
    audit(p, y)
    assert (d / "wrist_physics_errors.log").stat().st_size == 0
    assert str(p["policy"]) == str(y["checkpoint"]) and (p["split"] == 2).all()
    assert int(y["command_dim"]) == 21 and str(y["physics"]) == "weave"
    meta = json.loads((root / "updated/training.json").read_text())
    assert digest(Path(str(y["checkpoint"]))) == meta["actor"]
    assert digest(root / "updated/effects.pt") == meta["selector"]
    assert digest(root / "train/wrist.npz") == meta["labels"]
    n = len(b["pick"])
    width = K * 3 + 1
    grid = np.arange(n * width).reshape(n, width)
    assert (p["case"][grid] == np.arange(n)[:, None]).all() and (
        p["lane"][grid] == np.arange(width)
    ).all()
    keys = ("task", "host", "clock", "goal", "quat", "mass_ratio", "reset_joint_pos")
    for k in keys:
        assert (p[k][grid] == p[k][grid[:, :1]]).all()
    idx = grid[:, 0, None] + b["pick"]
    assert np.array_equal(p["detail"][idx[:, 1]], p["detail"][grid[:, -1]])
    assert (y["horizon"] == 430).all() and (p["host"] // 5 % 5 == 0).all()
    y["clean_hold"] = y["settled_joint"] & y["aligned_stable"] & ~y["fall"]
    y["clean_end"] = y["settled_joint"] & y["aligned_end"] & ~y["fall"]
    # "settled" requires first established contact near the intended regions,
    # little motion before contact, and an aligned hand shape at a later tick.
    metrics = [
        "contact",
        "goal",
        "joint",
        "stable",
        "settled_request",
        "settled_joint",
        "clean_hold",
        "clean_end",
        "fall",
        "dropped",
        "supported_lift",
    ]

    def count(r):
        return dict(
            n=int(r.size),
            **{k: int(y[k][r].sum()) for k in metrics},
            med_min_cm=round(float(np.median(y["min_m"][r])) * 100, 2),
            med_end_cm=round(float(np.median(y["end_m"][r])) * 100, 2),
        )

    def contrast(rows, a, b):
        a, b = a[rows], b[rows]
        fam = p["host"][grid[rows, 0]] // 5
        ids = np.unique(fam)
        # Blocks retain all trials and variants belonging to each reference family.
        draw = np.random.default_rng(61226).integers(len(ids), size=(5000, len(ids)))
        stats = {}
        for k in ("joint", "settled_joint", "clean_hold", "clean_end"):
            diff = y[k][b].astype(float) - y[k][a].astype(float)
            num = np.array([diff[fam == i].sum() for i in ids])
            den = np.array([(fam == i).sum() for i in ids])
            boot = num[draw].sum(1) / den[draw].sum(1)
            stats[k] = dict(
                gains=int((diff > 0).sum()),
                losses=int((diff < 0).sum()),
                delta_pp=round(100 * float(diff.mean()), 2),
                block_interval_pp=np.round(
                    np.quantile(boot, [0.025, 0.975]) * 100, 2
                ).tolist(),
            )
        return stats

    tags = b["methods"].tolist()
    ids = grid[:, 0]
    goals = p["goal_id"][ids]
    mass = p["mass_ratio"][ids]
    cohorts = {
        "all": np.ones(n, bool),
        "nominal": mass == 1,
        "heavy": mass > 1,
        **{k: goals == i for i, k in enumerate(("move", "lift", "rotate"))},
    }
    result = {}
    for label, mask in cohorts.items():
        summary = {}
        for j, k in enumerate(tags):
            q = grid[mask, j * K : (j + 1) * K]
            summary[k] = dict(
                selected=count(idx[mask, j]),
                first=count(q[:, 0]),
                all_candidates=count(q),
                unsupported=int(b["reject"][mask, j].sum()),
                hindsight={
                    name: int(y[name][q].any(1).sum())
                    for name in ("joint", "settled_joint", "clean_hold")
                },
            )
        summary["repeat"] = count(grid[mask, -1])
        summary["feedback_vs_parent"] = contrast(mask, idx[:, 1], idx[:, 2])
        summary["repeat_vs_parent"] = contrast(mask, idx[:, 1], grid[:, -1])
        summary["post_vs_demo"] = contrast(mask, idx[:, 0], idx[:, 2])
        summary["families"] = int(len(np.unique(p["host"][ids[mask]] // 5)))
        result[label] = summary
    with (d / "choices.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "host",
                "goal_id",
                "mass_ratio",
                "method",
                "lane",
                *metrics,
                "min_m",
                "end_m",
                "end_rad",
            ]
        )
        for i in range(n):
            for name, row in zip(tags + ["repeat"], [*idx[i], grid[i, -1]]):
                w.writerow(
                    [
                        i,
                        p["host"][row],
                        goals[i],
                        mass[i],
                        name,
                        p["lane"][row],
                        *[int(y[k][row]) for k in metrics],
                        *[y[k][row] for k in ("min_m", "end_m", "end_rad")],
                    ]
                )
    (d / "report.json").write_text(json.dumps(result, indent=2))
    print("held-out selected", [(k, result["all"][k]["selected"]) for k in tags])
    print("feedback vs parent", result["all"]["feedback_vs_parent"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    report(a.parse_args().root)
