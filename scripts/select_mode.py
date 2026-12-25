"""Train on generated lanes only. Ranking inputs exclude every post-reset field."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def features(p):
    c = p["task"]
    g = c[:, -9:]
    x = p["center"]
    arm = p["arm"][:, :, 0] - x
    h = p["path"][:, -1] - p["path"][:, -3]
    # Include agreement between planned early object displacement and requested translation.
    cos = (p["effect"] * g[:, :3]).sum(1) / (
        np.linalg.norm(p["effect"], axis=1) * np.linalg.norm(g[:, :3], axis=1) + 1e-6
    )
    return torch.from_numpy(
        np.column_stack(
            [
                c[:, :62],
                c[:, 124:],
                x.reshape(len(x), -1),
                arm.reshape(len(x), -1),
                h.reshape(len(x), -1),
                p["effect"],
                cos,
                p["quality"],
                p["miss"],
                p["penetration"],
                p["detail"][:, :, -33:].reshape(len(x), -1),
            ]
        )
    ).float()


def model(d):
    return nn.Sequential(
        nn.Linear(d, 96),
        nn.SiLU(),
        nn.Dropout(0.12),
        nn.Linear(96, 48),
        nn.SiLU(),
        nn.Linear(48, 5),
    )


def score(logits):
    return logits.sigmoid() @ logits.new_tensor([0.25, 0.55, 1.0, 2.0, -1.0])


def learn(p, y):
    x = features(p)
    train = (p["lane"] >= 2) & (p["split"] == 0)
    val = (p["lane"] >= 2) & (p["split"] == 1)
    a = x[train]
    mu = a.mean(0)
    sd = a.std(0).clamp_min(0.025)
    x = ((x - mu) / sd).clamp(-4, 4)
    a = x[train]
    labels = torch.tensor(
        np.stack(
            [y[key] for key in ["contact", "useful", "joint", "stable", "fall"]], 1
        )
    ).float()
    b = labels[train]
    k = int(p["lane"].max()) - 1
    truth = (b @ torch.tensor([0.25, 0.55, 1.0, 2.0, -1.0])).view(-1, k)
    gt = truth[:, :, None] - truth[:, None, :]
    pairs = gt > 0.1
    torch.manual_seed(71)
    net = model(x.size(1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = float("inf")
    for epoch in range(180):
        net.train()
        out = net(a)
        z = score(out).view(-1, k)
        diff = z[:, :, None] - z[:, None, :]
        loss = F.binary_cross_entropy_with_logits(out, b)
        if pairs.any():
            loss = loss + 0.18 * F.softplus(-diff[pairs]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            v = F.binary_cross_entropy_with_logits(net(x[val]), labels[val]).item()
            if v < best:
                best = v
                saved = dict(
                    mu=mu,
                    sd=sd,
                    state={k: t.clone() for k, t in net.state_dict().items()},
                    epoch=epoch,
                )
    return saved


@torch.no_grad()
def predict(p, ck):
    x = features(p)
    net = model(x.size(1))
    net.load_state_dict(ck["state"])
    return score(net.eval()(((x - ck["mu"]) / ck["sd"]).clamp(-4, 4))).numpy()


def utility(y):
    return (
        0.25 * y["contact"]
        + 0.55 * y["useful"]
        + y["joint"]
        + 2.0 * y["stable"]
        - 1.0 * y["fall"]
        + 0.1 * y["progress"]
    )


def feedback(p, y):
    # No advantage for a mere touch or failed transport, no test/validation updates.
    good = (
        (p["split"] == 0)
        & (p["lane"] >= 2)
        & y["joint"]
        & ~y["fall"]
        & (p["miss"] < 0.08)
        & (p["penetration"] < 0.035)
    )
    w = 1.0 + 2 * y["stable"] + y["useful"]
    group = np.bincount(p["host"][good], weights=w[good], minlength=p["host"].max() + 1)
    return dict(
        **{k: p[k][good] for k in ["context", "code", "host", "split", "lane"]},
        weight=(w[good] / group[p["host"][good]]).astype("f"),
    )


def report(p, y, pred, split):
    k = int(p["lane"].max()) + 1
    idx = np.flatnonzero(p["split"] == split).reshape(-1, k)
    assert np.all(p["lane"][idx] == np.arange(k)) and np.all(
        p["host"][idx] == p["host"][idx[:, :1]]
    )
    g = idx[:, 2:]

    def top(s):
        return g[np.arange(len(g)), s[g].argmax(1)]

    choices = dict(
        A=idx[:, 0],
        B=idx[:, 1],
        random_expected=g,
        geometry=top(p["quality"]),
        selected=top(pred),
        oracle=top(utility(y)),
    )
    summary = {}
    for name, j in choices.items():
        summary[name] = {
            key: round(float(y[key][j].mean()), 4)
            for key in (
                "old_hit",
                "contact",
                "useful",
                "goal",
                "joint",
                "stable",
                "end_stable",
                "fall",
                "min_m",
                "end_m",
            )
        }
    summary["oracle_joint"] = int(y["joint"][g].any(1).sum())
    summary["oracle_stable"] = int(y["stable"][g].any(1).sum())
    summary["n"] = len(g)
    return summary, choices["selected"]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("dir", type=Path)
    a.add_argument("--actor", default="wrist")
    a.add_argument("--frozen", type=Path)
    args = a.parse_args()
    d = args.dir
    p = dict(np.load(d / "pool.npz"))
    y = dict(np.load(d / (args.actor + ".npz")))
    for k in ("host", "lane"):
        assert np.array_equal(p[k], y[k])
    if args.actor == "program":
        # Reports for V2 use the stricter hand-shape criterion. Keep raw labels in the simulator artifact.
        y.update(
            contact=y["aligned"],
            joint=y["aligned_joint"],
            stable=y["aligned_stable"],
            end_stable=y["aligned_end"],
            useful=y["aligned"] & y["useful"],
        )
    ck = learn(p, y) if not args.frozen else torch.load(args.frozen, weights_only=True)
    if not args.frozen:
        ck["actor"] = str(y["checkpoint"])
        torch.save(ck, d / (args.actor + "_score.pt"))
    assert ck["actor"] == str(y["checkpoint"])
    pred = predict(p, ck)
    output = {}
    picks = []
    for j, key in enumerate(("train", "val", "test")):
        output[key], sel = report(p, y, pred, j)
        picks.extend(sel.tolist())
    out = d / (args.actor + "_report.json")
    out.write_text(json.dumps(output, indent=2))
    np.savez(
        d / (args.actor + "_selected.npz"),
        index=picks,
        host=p["host"][picks],
        lane=p["lane"][picks],
        scores=pred,
    )
    pos = feedback(p, y)
    if len(pos["host"]):
        np.savez(
            d
            / (
                "feedback.npz"
                if args.actor == "wrist"
                else args.actor + "_feedback.npz"
            ),
            **pos,
        )
    print(
        "positive candidates / distinct tasks", len(pos["host"]), len(set(pos["host"]))
    )
    print(output["test"])


if __name__ == "__main__":
    main()
