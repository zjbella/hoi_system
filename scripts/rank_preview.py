"""Optional physics-assisted reranking and diagnostics using separate repeats.

The contact verdict is available by the end of the command window. Do not
consult goal, later transport or termination when choosing a candidate.
"""

import numpy as np


def rerank(prob, confirmed, budget):
    """Keep the highest-ranked confirmed request among the shortlisted candidates."""
    if prob.shape != confirmed.shape or not 0 < budget <= prob.shape[1]:
        raise ValueError("Invalid shortlist")
    order = np.argsort(-prob, axis=1, kind="stable")[:, :budget]
    good = np.take_along_axis(confirmed, order, axis=1)
    supported = np.take_along_axis(prob, order, axis=1) > 0
    # All false returns 0 -> back off to the original top choice.
    return order[np.arange(len(order)), (good & supported).argmax(1)]


def probe(prob, verdict, rows, labels):
    # The FIRST pass supplies the verdict. Only the second, independent
    # execution contributes to measured task success. Reverse as a sensitivity check.
    out = {}
    for budget in [1, 2, 4]:
        result = []
        for i in [0, 1]:
            idx = rerank(prob, verdict[rows[i]], budget)
            actual = labels[rows[1 - i, np.arange(len(idx)), idx]]
            result.append(actual.sum(0).tolist())
        out[str(budget)] = result
    return out


def breakdown(prob, verdict, rows, labels, families, goals, valid):
    """Paired family bootstrap. Both directions remain in the same task block."""
    names = ("joint", "hold", "end", "goal", "request", "unsafe")
    groups = np.unique(families)
    boot = np.random.default_rng(280).integers(len(groups), size=(10000, len(groups)))
    out = {}
    baseline = None
    for budget in [1, 2, 4]:
        selected = np.stack(
            [rerank(prob, verdict[rows[1 - i]], budget) for i in range(2)]
        )
        chosen = rows[np.arange(2)[:, None], np.arange(len(prob)), selected]
        value = labels[chosen]
        if baseline is None:
            baseline = value
        diff = value - baseline
        block = np.stack([diff[:, families == f].mean((0, 1)) for f in groups])
        interval = np.quantile(block[boot].mean(1), [0.025, 0.975], axis=0) * 100
        possible = (labels[rows, 0].astype(bool) & valid).any(2)
        missed = possible & (value[:, :, 0] == 0)
        summary = {
            key: dict(
                percent=round(float(value[:, :, j].mean() * 100), 2),
                delta_pp=round(float(diff[:, :, j].mean() * 100), 2),
                ci=interval[:, j].round(2).tolist(),
            )
            for j, key in enumerate(names)
        }
        out[str(budget)] = dict(
            summary=summary,
            possible_missed=missed.sum(1).tolist(),
            failed_request=(missed & (value[:, :, 4] == 0)).sum(1).tolist(),
            request_passed=(missed & (value[:, :, 4] == 1)).sum(1).tolist(),
            by_goal={
                key: value[:, goals == j].sum(1).tolist()
                for j, key in enumerate(("move", "lift", "turn", "pull"))
            },
        )
    return out
