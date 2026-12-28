"""Evaluate predeclared selectors, recover shuffled replicas, report selection noise."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from feedback_cycle import digest
from intent_replay import check
from intent_score import LABELS, targets
from outcomes import group_ids, read
from rank_preview import breakdown, probe


def report(root):
    d = root / "test"
    p, y = check(d)
    b = read(d / "choices.npz")
    assert b["scorer_sha"] == digest(root / "updated/effects.pt")
    assert b["flow_sha"] == digest(root / "updated/response_flow.pt")
    n, methods, k = b["prob"].shape
    assert not np.intersect1d(
        json.loads((root / "updated/training.json").read_text())["family"], p["family"]
    ).size
    assert (p["split"] == 2).all() and (y["horizon"] == 430).all()
    grid = group_ids(p)
    order = b["order"].reshape(2, -1)
    np.testing.assert_array_equal(
        np.sort(order, axis=1), np.tile(np.arange(n * k), (2, 1))
    )
    rows = (
        np.argsort(order, axis=1).reshape(2, n, k) + np.arange(2)[:, None, None] * n * k
    )
    for key in (
        "goal",
        "quat",
        "task",
        "host",
        "clock",
        "arm",
        "center",
        "mass_ratio",
        "clip",
        "detail",
    ):
        np.testing.assert_array_equal(p[key][rows[0]], p[key][rows[1]])
    for key in ("task", "clock", "mass_ratio"):
        assert (p[key][grid] == p[key][grid[:, :1]]).all()
    anchor = rows[0, :, 0]
    kd = bool(b.get("preview_distillation", False))
    names = (
        ("original", "distilled", "matched")
        if kd
        else ("her", "rank", "rank_no_effect")
    )
    sel = {name: rows[:, np.arange(n), b["pick"][:, j]] for j, name in enumerate(names)}
    fam = p["family"][anchor]
    goal = p["goal_id"][anchor]
    label = targets(y).astype(int)
    valid = (p["miss"][rows[0]] <= 0.06) & (p["penetration"][rows[0]] <= 0.035)
    joint = label[rows, 0].astype(bool) & valid
    stats = {}

    def count(r, mask):
        return {
            name: label[r[:, mask], i].sum(1).tolist() for i, name in enumerate(LABELS)
        }

    for j, name in enumerate(names):
        r = sel[name]
        ranked = rows[:, np.arange(n)[:, None], np.argsort(-b["prob"][:, j], axis=1)]
        stats[name] = dict(
            count=count(r, np.ones(n, bool)),
            repeated_success=int(label[r, 0].all(0).sum()),
            disagreement=int((label[r[0], 0] != label[r[1], 0]).sum()),
            top2=label[ranked[:, :, :2], 0].any(2).sum(1).tolist(),
            by_task={
                key: count(r, goal == i)
                for i, key in enumerate(("move", "lift", "turn", "pull"))
            },
        )
    delta = label[sel[names[1]]] - label[sel[names[0]]]
    families = np.unique(fam)
    values = np.stack([delta[:, fam == v].mean((0, 1)) for v in families])
    draws = np.random.default_rng(490217).integers(
        len(values), size=(10000, len(values))
    )
    ci = 100 * np.quantile(values[draws].mean(1), [0.025, 0.975], axis=0)
    change = {
        labelname: dict(
            pp=round(float(delta[..., j].mean() * 100), 2),
            interval=ci[:, j].round(2).tolist(),
            gains=(delta[..., j] > 0).sum(1).tolist(),
            losses=(delta[..., j] < 0).sum(1).tolist(),
        )
        for j, labelname in enumerate(LABELS)
    }
    diag = {}
    for key, r in sel.items():
        lost = joint.any(2) & (label[r, 0] == 0)
        diag[key] = dict(
            missed=lost.sum(1).tolist(),
            failed_request=(lost & (label[r, 4] == 0)).sum(1).tolist(),
            request_ok_goal_failed=(lost & (label[r, 4] == 1) & ~y["goal"][r])
            .sum(1)
            .tolist(),
        )
    out = dict(
        n=n,
        k=k,
        families=len(families),
        blocked=int(b["blocked"].sum()),
        scores=stats,
        delta=change,
        failures=diag,
        different_pick=int((sel[names[0]][0] != sel[names[1]][0]).sum()),
        oracle=joint.any(2).sum(1).tolist(),
        repeatable_oracle=int(joint.all(0).any(1).sum()),
        random=(joint.sum(2) / valid.sum(1).clip(1)).mean(1).tolist(),
    )
    out["preview"] = probe(b["prob"][:, 1], y["settled_request"], rows, label)
    out["preview_analysis"] = breakdown(
        b["prob"][:, 1], y["settled_request"], rows, label, fam, goal, valid
    )
    if kd:
        from preview_distill import compare

        out["distillation"] = compare(rows, b, label, y["settled_request"], fam, draws)
    (d / "report.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    with (d / "cases.csv").open("w") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "case",
                "host",
                "family",
                "goal_id",
                "mass",
                "method",
                "row1",
                "row2",
                "joint1",
                "joint2",
                "hold1",
                "hold2",
            ]
        )
        for i, t in enumerate(anchor):
            for key, r in sel.items():
                w.writerow(
                    [
                        i,
                        p["host"][t],
                        fam[i],
                        goal[i],
                        p["mass_ratio"][t],
                        key,
                        *r[:, i],
                        *label[r[:, i], 0],
                        *label[r[:, i], 1],
                    ]
                )
    print({k: v["count"] for k, v in stats.items()})
    print(change)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    report(a.parse_args().root)
