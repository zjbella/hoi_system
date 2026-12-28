"""Matched inference under previously unseen rollout families. No label-based selection."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from feedback_cycle import digest
from outcomes import audit, group_ids, read


def reasons(root):
    d = root / "verify"
    c, y = read(d / "candidate.npz"), read(d / "wrist.npz")
    accepted = read(root / "updated/hindsight.npz")["rows"]
    flags = {
        "goal_missed": ~y["goal"],
        "contact_missed": ~y["contact"],
        "first_region_missed": ~y["first_region"],
        "shape_missed": ~y["aligned"],
        "precontact_motion": y["precontact_motion"] > 0.05,
        "pose_after_contact_missed": ~y["aligned_joint"],
        "hold_missed": ~y["aligned_stable"],
        "invalid_effect": ~y["valid_15"],
        "tipped": y["tipped"],
        "fall": y["fall"],
        "dropped": y["dropped"],
        "lost_lift": y["lost_lift"],
        "unsupported_lift": (c["kind"] == "supported_lift")
        & (y["requested_held_lift"] < 0.07),
    }
    ok = np.isin(c["rows"], accepted)
    np.testing.assert_array_equal(ok, ~np.logical_or.reduce(list(flags.values())))
    with open(d / "audit.csv", "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "row",
                "source_row",
                "task",
                "kind",
                "tick",
                "accepted",
                "reasons",
                "min_m",
                "end_m",
                "end_rad",
            ]
        )
        for i, row in enumerate(c["rows"]):
            w.writerow(
                [
                    i,
                    row,
                    c["case"][i],
                    c["kind"][i],
                    c["tick"][i],
                    ok[i],
                    "|".join(k for k, mask in flags.items() if mask[i]),
                    y["min_m"][i],
                    y["end_m"][i],
                    y["end_rad"][i],
                ]
            )
    return dict(
        proposed=len(ok),
        reached=int(y["goal"].sum()),
        settled_joint=int(y["settled_joint"].sum()),
        held=int((y["settled_joint"] & y["aligned_stable"]).sum()),
        accepted=len(accepted),
        failures={k: int(v.sum()) for k, v in flags.items()},
    )


def report(root):
    d = root / "test"
    for line in (d / "precommit.sha256").read_text().splitlines():
        sha, file = line.split()
        if digest(d / file) != sha:
            raise ValueError("Test choices changed")
    p, y, pick = [read(d / (name + ".npz")) for name in ("pool", "wrist", "choices")]
    audit(p, y)
    if (d / "wrist_physics_errors.log").stat().st_size:
        raise ValueError("Invalid physics run")
    tr = read(root / "train/pool.npz")
    assert (p["split"] == 2).all() and (p["family"] % 5 == 0).all()
    assert str(p["archive_sha"]) == str(tr["archive_sha"])
    assert not np.intersect1d(p["family"], tr["family"]).size
    assert (y["horizon"] == 430).all() and str(y["physics"]) == "weave"
    assert str(y["checkpoint"]) == str(p["policy"]) and int(y["command_dim"]) == 21
    meta = [
        json.loads((root / f / "training.json").read_text())
        for f in ("control", "updated")
    ]
    for field in (
        "seed",
        "steps",
        "actor",
        "pool",
        "parent",
        "selector",
        "labels",
        "pairs",
    ):
        assert meta[0][field] == meta[1][field]
    assert digest(Path(str(y["checkpoint"]))) == meta[0]["actor"]
    assert meta[0]["pool"] == digest(root / "train/pool.npz")
    assert meta[0]["labels"] == digest(root / "train/wrist.npz")
    assert meta[1]["hindsight"]["replay_labels"] == digest(root / "verify/wrist.npz")
    grid = group_ids(p)
    n, width = grid.shape
    k = int(pick["k"])
    assert width == 2 * k + 1 and pick["pick"].shape == (n, 2)
    np.testing.assert_array_equal(pick["pick"] // k, np.broadcast_to([0, 1], (n, 2)))
    for model in ("control", "updated"):
        assert digest(root / model / "effects.pt") == meta[0]["selector"]
    for name in ("task", "clock", "goal", "quat", "family", "mass_ratio"):
        assert (p[name][grid] == p[name][grid[:, :1]]).all()
    a, b = (grid[:, 0, None] + pick["pick"]).T
    repeat = grid[:, -1]
    for key in ("arm", "center", "path", "active", "clip"):
        np.testing.assert_array_equal(p[key][a], p[key][repeat])
    y["hold"] = y["settled_joint"] & y["aligned_stable"] & ~y["fall"]
    y["end"] = y["settled_joint"] & y["aligned_end"] & ~y["fall"]
    fields = (
        "contact",
        "goal",
        "joint",
        "settled_request",
        "settled_joint",
        "hold",
        "end",
        "fall",
        "dropped",
        "tipped",
    )
    family = p["family"][a]
    kinds = p["goal_id"][a]

    def comparisons(mask):
        l, r, ref = a[mask], b[mask], repeat[mask]
        fam = family[mask]
        ids, counts = np.unique(fam, return_counts=True)
        samples = np.random.default_rng(2812).integers(len(ids), size=(5000, len(ids)))
        stats = {}
        for key in fields:
            x = y[key]
            deltas = x[r].astype(int) - x[l].astype(int)
            sums = np.array([deltas[fam == j].sum() for j in ids])
            ci = np.percentile(
                sums[samples].sum(1) / counts[samples].sum(1) * 100, [2.5, 97.5]
            )
            stats[key] = dict(
                control=int(x[l].sum()),
                her=int(x[r].sum()),
                repeat=int(x[ref].sum()),
                wins=int((deltas > 0).sum()),
                losses=int((deltas < 0).sum()),
                repeat_disagreements=int((x[l] != x[ref]).sum()),
                delta_pp=round(100 * float(deltas.mean()), 2),
                cluster_ci_pp=ci.round(2).tolist(),
            )
        for key in ("hold", "settled_joint"):
            all_candidates = y[key][grid[mask, : 2 * k]].reshape(-1, 2, k)
            stats[key]["any_of_k"] = all_candidates.any(-1).sum(0).tolist()
            stats[key]["all_samples"] = all_candidates.sum((0, 2)).tolist()
        return dict(tasks=len(l), families=len(ids), results=stats)

    centers = p["center"][grid]
    shifts = np.linalg.norm(centers[:, :k] - centers[:, k : 2 * k], axis=-1)
    chosen_shifts = np.linalg.norm(p["center"][a] - p["center"][b], axis=-1)
    result = dict(
        median_same_noise_hand_shift_mm=float(np.median(shifts) * 1000),
        median_selected_hand_shift_mm=float(np.median(chosen_shifts) * 1000),
        changed_choices=int((pick["pick"][:, 0] != pick["pick"][:, 1] - k).sum()),
        verification=reasons(root),
        k=k,
        abstain=pick["blocked"].sum(0).tolist(),
        all=comparisons(np.ones(n, bool)),
        by_goal={
            name: comparisons(kinds == i)
            for i, name in enumerate(("move", "lift", "turn"))
        },
        by_mass={
            str(m): comparisons(p["mass_ratio"][a] == m)
            for m in np.unique(p["mass_ratio"][a])
        },
    )
    (d / "report.json").write_text(json.dumps(result, indent=2))
    with open(d / "trials.csv", "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "case",
                "family",
                "goal_id",
                "mass_ratio",
                "method",
                "row",
                *fields,
                "min_m",
                "end_m",
                "end_rad",
            ]
        )
        for i in range(n):
            for method, rows in (("control", a), ("her", b), ("repeat", repeat)):
                j = rows[i]
                w.writerow(
                    [
                        i,
                        family[i],
                        kinds[i],
                        p["mass_ratio"][j],
                        method,
                        j,
                        *[y[t][j] for t in (*fields, "min_m", "end_m", "end_rad")],
                    ]
                )
    print(json.dumps(result["all"], indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    report(cli.parse_args().root)
