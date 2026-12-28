"""Score precommitted decisions, with bootstrap blocks at motion family level."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from effect_flow import matrix, rotate_vectors
from generate import load
from intent_execution import predict
from intent_replay import check
from intent_score import LABELS, targets
from outcomes import axes, group_ids, read, rot6


def report(root):
    d = root / "test"
    p, y = check(d)
    b = read(d / "choices.npz")
    grid = group_ids(p)
    assert (
        (p["split"] == 2).all()
        and (p["family"] % 5 == 0).all()
        and (y["horizon"] == 430).all()
    )
    n, w = grid.shape
    assert w == 10
    a = grid[:, 0, None, None] + b["pick"]
    ix = grid[:, -1]
    duplicate = grid[:, -2]
    for key in ("task", "clock", "mass_ratio", "goal", "quat", "family"):
        assert (p[key][grid] == p[key][grid[:, :1]]).all()
    for key in ("center", "arm", "clip", "path"):
        np.testing.assert_array_equal(p[key][ix], p[key][ix[b["common"]]])
        np.testing.assert_array_equal(p[key][duplicate], p[key][a[:, 0, 0]])
    np.testing.assert_array_equal(p["task"][ix, :-9], p["task"][ix[b["common"]], :-9])
    fam = p["family"][ix]
    category = p["goal_id"][ix]
    labels = targets(y)
    columns = (*LABELS, "fall", "dropped", "contact")
    observed = np.c_[labels, y["fall"], y["dropped"], y["contact"]].astype(int)

    def summary(rows):
        return dict(
            n=len(rows), **{k: int(v) for k, v in zip(columns, observed[rows].sum(0))}
        )

    groups = {"old": "legacy", "plain": "new_without_HER", "her": "new_with_HER"}
    arms = {
        f"{g}_{s}": a[:, i, j]
        for i, g in enumerate(("parent", "intent"))
        for j, s in enumerate(groups)
    }
    arms["repeat"] = duplicate

    def table(mask):
        return {k: summary(v[mask]) for k, v in arms.items()}

    family = np.unique(fam)
    draws = np.random.default_rng(28).integers(len(family), size=(5000, len(family)))

    def contrast(name, other):
        delta = observed[arms[name]] - observed[arms[other]]
        means = np.stack([delta[fam == j].mean(0) for j in family])
        ci = np.percentile(means[draws].mean(1) * 100, [2.5, 97.5], axis=0)
        return {
            k: dict(
                change_pp=round(float(delta[:, i].mean() * 100), 2),
                interval=ci[:, i].round(2).tolist(),
                gains=int((delta[:, i] > 0).sum()),
                losses=int((delta[:, i] < 0).sum()),
            )
            for i, k in enumerate(columns[:3])
        }

    def calibration(rows):
        error = (b["scores"][rows] - labels[rows, None]) ** 2
        return {
            key: error[:, i].mean(0).round(5).tolist()
            for i, key in enumerate(["plain", "her"])
        }

    # Concordance for *the same* request under different goals. Only pairs
    # with opposing outcomes can say which goal was easier for that request.
    fixed = np.stack([ix[category == j] for j in range(4)], axis=1)
    assert (p["host"][fixed] == p["host"][fixed[:, :1]]).all()
    assert (p["mass_ratio"][fixed] == p["mass_ratio"][fixed[:, :1]]).all()
    i, j = np.triu_indices(4, 1)
    left, right = fixed[:, i].flatten(), fixed[:, j].flatten()
    concordance = {}
    for col, label in enumerate(LABELS):
        delta = labels[left, col] - labels[right, col]
        pair = delta != 0
        gap = b["scores"][left, :, col] - b["scores"][right, :, col]
        ok = (delta[:, None] * gap)[pair]
        concordance[label] = dict(
            pairs=int(pair.sum()),
            correct=(ok > 0).sum(0).tolist(),
            ties=(ok == 0).sum(0).tolist(),
        )
    effect = {}
    with np.load(d / "wrist.trace.npz") as trace:
        np.testing.assert_array_equal(trace["rows"], np.arange(len(p["task"])))
        pose = trace["state"][:, :, 60:67].copy()
        qs = pose[:, :, 3:]
        np.testing.assert_allclose(pose[0, ix], pose[0, ix[b["common"]]], atol=1e-4)
    # For pull, distinguish transient forward motion from actual transport.
    forward = p["reset_object_pos_w"][ix] - p["reset_root_pos_w"][ix]
    forward[:, 2] = 0
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    motion = ((pose[:, ix, :3] - pose[0, ix, :3]) * forward).sum(-1)
    signed_summary = {}
    for j, kind in enumerate(b["goals"]):
        mask = category == j
        ids = np.flatnonzero(mask)
        end = y["length"][ix[mask]].astype(int)
        final = motion[end, ids]
        signed_summary[str(kind)] = dict(
            final_median_m=float(np.median(final)),
            initial_to_goal_median_m=float(np.median(y["initial_m"][ix[mask]])),
            final_error_median_m=float(np.median(y["end_m"][ix[mask]])),
            final_pulled_10cm=int((final < -0.10).sum()),
            final_pushed_10cm=int((final > 0.10).sum()),
            held_median_m=float(np.median(y["requested_held_lift"][ix[mask]])),
        )
    # Compare with the same axes used in training. Do not turn censored rows into zeros.
    preds = [
        ("fixed", ix, b["fixed_prediction"]),
        ("generated", grid[:, 4:8].flatten(), b["forecast"]),
    ]
    readout = root / "updated/execution.pt"
    if readout.exists():
        expected = predict(p, load(readout))
        for name, rows, _ in preds.copy():
            preds.append((name + "_execution", rows, expected[rows]))
    for key, ids, pred in preds:
        effects = {}
        for steps, start in [(15, 0), (30, 8), (50, 14)]:
            m = y["valid_" + str(steps)][ids]
            rows = ids[m]
            r = matrix(qs[y["contact_time"][rows], rows]).transpose(0, 2, 1) @ rot6(
                p["task"][rows, 133:139]
            )
            actual = rotate_vectors(y["effect_" + str(steps)][rows, :6], r)
            diff = pred[m, start : start + 6] - actual
            effects[str(steps)] = dict(
                valid=len(rows),
                translation_mae_cm=float(
                    np.linalg.norm(diff[:, :3], axis=1).mean() * 100
                ),
                rotvec_error_rad=float(np.linalg.norm(diff[:, 3:], axis=1).mean()),
            )
            if steps == 30 and key.startswith("fixed"):
                fwd = axes(p["task"][rows])[:, :, 0]
                for j, kind in enumerate(b["goals"]):
                    sel = p["goal_id"][rows] == j

                    def signed(v):
                        return (
                            np.median(
                                np.c_[(v[:, :3] * fwd).sum(1), v[:, 2], v[:, 5]][sel], 0
                            )
                            .round(4)
                            .tolist()
                        )

                    effects[str(kind)] = dict(
                        n=int(sel.sum()),
                        pred=signed(pred[m, start : start + 6]),
                        actual=signed(actual),
                    )
        valid = y["valid_15"][ids]
        effects["held_error_cm"] = float(
            100 * np.mean(abs(pred[valid, 6] - y["requested_held_lift"][ids[valid]]))
        )
        effect[key] = effects
    result = dict(
        tasks=n,
        families=len(family),
        overall=table(np.ones(n, bool)),
        by_task={str(k): table(category == j) for j, k in enumerate(b["goals"])},
        fixed_transport=signed_summary,
        fixed_concordance=concordance,
        brier_labels=LABELS,
        brier_fixed=calibration(ix),
        brier_all=calibration(grid[:, :8].flatten()),
        fixed_by_goal={
            str(k): summary(ix[category == j]) for j, k in enumerate(b["goals"])
        },
        effects=effect,
        ceiling={
            k: labels[grid[:, i : i + 4]].max(1).sum(0).astype(int).tolist()
            for i, k in [(0, "parent"), (4, "intent")]
        },
        comparisons={
            u + "_vs_" + v: contrast(u, v)
            for u, v in [
                ("intent_her", "parent_old"),
                ("intent_her", "intent_plain"),
                ("intent_her", "parent_her"),
                ("parent_her", "parent_plain"),
                ("repeat", "parent_old"),
            ]
        },
        no_valid_geometry=b["blocked"].sum(0).tolist(),
    )
    (d / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    with open(d / "cases.csv", "w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "case",
                "family",
                "goal",
                "mass",
                "method",
                "row",
                *columns,
                "min_m",
                "end_m",
            ]
        )
        for t in range(n):
            for key, rows in {**arms, "fixed": ix}.items():
                i = rows[t]
                writer.writerow(
                    [
                        t,
                        fam[t],
                        b["goals"][category[t]],
                        p["mass_ratio"][i],
                        key,
                        i,
                        *observed[i],
                        y["min_m"][i],
                        y["end_m"][i],
                    ]
                )
    print(json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    report(a.parse_args().root)
