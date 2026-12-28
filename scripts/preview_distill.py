"""Offline imitation of the physics-assisted candidate selector.

Labels from simulated contact decide which candidate the teacher would choose.
At deployment the student scores each candidate independently from pre-action
features. The direct-outcome control uses the same labels, data and architecture.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from feedback_cycle import digest
from generate import load, posterior
from hindsight import check_train
from intent_replay import check
from outcomes import group_ids, read
from rank_preview import rerank
from select_rank import fit
from torch.nn import functional as F


def teacher(prob, confirmed, p, old_groups=0):
    """Use only extra feedback, never score the old model on its own train data."""
    check_train(p)
    grid = group_ids(p)
    assert prob.shape == confirmed.shape == grid.shape
    assert np.allclose(prob.sum(1), 1) and np.isfinite(prob).all()
    valid = prob > 0
    approved = valid & confirmed
    pref = rerank(prob, confirmed, prob.shape[1])
    switched = pref != prob.argmax(1)
    eligible = approved.any(1) & (valid & ~confirmed).any(1)
    mass = np.where(approved, prob, 0)
    mass = mass / mass.sum(1, keepdims=True).clip(1e-12)
    # A soft label allows two equally verified contacts to share credit.
    target = 0.70 * np.eye(prob.shape[1], dtype="f")[pref] + 0.30 * mass
    weight = eligible.astype("f") * np.where(switched, 2.0, 1.0)
    penalties = 0.60 * (
        np.maximum(0, p["miss"][grid] - 0.025) / 0.04
        + np.maximum(0, p["penetration"][grid] - 0.018) / 0.025
    )

    def pad(x):
        return torch.from_numpy(
            np.concatenate([np.zeros((old_groups, *x.shape[1:]), dtype=x.dtype), x])
        )

    return (
        pad(target.astype("f")),
        pad(weight.astype("f")),
        pad(valid),
        pad(penalties.astype("f")),
    ), dict(
        groups=len(prob),
        changes=int(switched.sum()),
        contrasts=int(eligible.sum()),
        verified=int(approved.any(1).sum()),
    )


def decision_loss(z, preview, idx):
    target, w, valid, penalty = (v[idx] for v in preview)
    # Same utility weights and geometry penalty used by generate.posterior.
    score = z[..., :6].sigmoid() @ z.new_tensor([3.0, 0.65, 0.25, 0.08, 0.14, -0.35])
    logits = ((score - penalty) / 0.55).masked_fill(~valid, -1e4)
    ce = -(target * F.log_softmax(logits, 1)).sum(1)
    return (ce * w).sum() / w.sum().clamp_min(1.0)


def train(root, parent):
    src = parent / "updated"
    frozen = load(src / "effects.pt")
    prior = {k: v for k, v in frozen.items() if k != "rank"}
    execution = load(src / "execution.pt")
    a, y0 = check(parent / "train")
    b, y1 = check(root / "train")
    for p in (a, b):
        check_train(p)
        assert str(p["policy"]) == frozen["actor"]
    assert execution["actor_sha"] == digest(Path(frozen["actor"]))
    assert (
        digest(parent / "train/wrist.npz")
        == json.loads((src / "training.json").read_text())["training_sha"]
    )
    info = read(root / "train/choices.npz")
    assert digest(src / "effects.pt") == info["scorer_sha"]
    assert digest(src / "response_flow.pt") == info["flow_sha"]
    old = group_ids(a)
    fresh = group_ids(b)
    prob = info["prob"][:, 0]
    np.testing.assert_allclose(
        prob, posterior(b, frozen, len(fresh))["prob"], atol=1e-6
    )
    prev, stats = teacher(prob, y1["settled_request"][fresh], b, len(old))

    def stack(u, v):
        return {
            k: np.concatenate([u[k], v[k]])
            for k in u.keys() & v.keys()
            if u[k].ndim
            and v[k].ndim
            and len(u[k]) == len(a["host"])
            and len(v[k]) == len(b["host"])
        }

    data = stack(a, b)
    data["case"] = np.arange(len(data["host"])) // 4
    labels = stack(y0, y1)
    out = root / "updated"
    out.mkdir(exist_ok=True)
    for name in ["execution.pt", "response_flow.pt"]:
        shutil.copyfile(src / name, out / name)
    print(stats, flush=True)
    for name, loss in [("effects", prev), ("matched", None)]:
        rank = fit(data, labels, prior, execution, preview=loss)
        torch.save(dict(prior, rank=rank), out / (name + ".pt"))
        print(name, rank["rows"], rank["epochs"], flush=True)
    (out / "training.json").write_text(
        json.dumps(
            dict(
                preview=stats,
                base=str(src),
                family=rank["family"].tolist(),
                rows=rank["rows"],
                epochs=rank["epochs"],
                feedback=[digest(x / "train/wrist.npz") for x in (parent, root)],
            ),
            indent=2,
        )
    )


def compare(rows, b, label, verdict, fam, draws):
    n = rows.shape[1]
    task = np.arange(n)
    pick = b["pick"]
    names = ["original", "distilled", "matched"]
    chosen = [label[rows[:, task, pick[:, j]]] for j in range(3)]
    prev = np.stack(
        [rerank(b["prob"][:, 0], verdict[rows[1 - i]], 4) for i in range(2)]
    )
    changed = prev != pick[:, 0]
    ix = rows[np.arange(2)[:, None], task, prev]
    result = {
        "teacher_switched": changed.sum(1).tolist(),
        "teacher_opposite_pass": label[ix].sum(1).tolist(),
    }
    # Measure how often the physics selector itself agrees after a lane shuffle.
    # This is repeatability, not an upper bound on a learned predictor.
    same = prev[0] == prev[1]
    result["physical_agreement_tasks"] = int(same.sum())
    result["physical_matched_switch"] = (same & changed).sum(1).tolist()
    result["changed_twice_same"] = int((same & changed.all(0)).sum())
    confirmed = verdict[rows]
    valid = b["prob"][:, 0] > 0
    result["contact_disagreement"] = int(((confirmed[0] != confirmed[1]) & valid).sum())
    result["valid_candidates"] = int(valid.sum())
    for name, idx in zip(names, pick.T):
        result[name + "_matched_switch"] = ((prev == idx) & changed).sum(1).tolist()
    delta = chosen[1] - chosen[2]
    blocks = np.stack([delta[:, fam == f].mean((0, 1)) for f in np.unique(fam)])
    result["gain_vs_matched_pp"] = (100 * delta.mean((0, 1))).round(3).tolist()
    result["interval_vs_matched"] = (
        (100 * np.quantile(blocks[draws].mean(1), [0.025, 0.975], axis=0))
        .T.round(3)
        .tolist()
    )
    return result


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("--parent", type=Path, default=Path("outputs/select28"))
    torch.set_num_threads(3)
    train(**vars(a.parse_args()))
