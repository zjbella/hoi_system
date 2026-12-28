"""Offline, on-generator feedback for one immutable 3BC actor.

Newly sampled commands compete only against proposals made for the same physical
initial state, goal, clock and payload. Reuse the parent's coordinate basis,
conditioning, and integration scheme. Never expose archive IDs to the network.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import hindsight
import numpy as np
import torch
import torch.nn.functional as F
from campaign import initial, pack_external
from effect_flow import Flow, model_context, quarter, rotate_vectors, transform
from generate import TRANSFER, load, physical_set, posterior, pretrained
from outcomes import audit, group_ids, read
from trial import external

K = 8


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def labels(p, y):
    """Rank the *execution*, including bad choices and failed requests."""
    audit(p, y)
    ids = group_ids(p)
    assert ids.shape[1] >= 2 and np.array_equal(
        p["case"][ids], np.broadcast_to(np.arange(len(ids))[:, None], ids.shape)
    )
    for name in ("task", "mass_ratio", "clock", "goal", "quat"):
        v = p[name][ids]
        assert (v == v[:, :1]).all()
    # Extra credit for establishing the requested configuration BEFORE moving.
    # Hitting the pose after a fall, or sweeping the table without grasping it,
    # cannot qualify as a positive example for updating the generator.
    clean = y["settled_joint"] & y["stable"] & ~y["fall"]
    score = (
        1.5 * clean
        + 0.6 * y["settled_joint"]
        + 0.65 * y["aligned_joint"]
        + 0.4 * y["end_stable"]
        + 0.35 * y["first_region"]
        + 0.35 * y["supported_lift"]
        + 0.20 * y["faithful_partial"]
        - 0.65 * y["lost_lift"]
        - 0.6 * y["early_other"]
        - 1.2 * y["fall"]
        - 0.5 * y["tipped"]
        - 0.4 * y["dropped"]
        - 0.20 * np.clip(y["end_m"], 0, 1)
    )
    # A physically labelled partial transfer is useful even for an otherwise
    # unsolved context. Do not copy the "best" when all commands failed.
    good = (
        y["valid_15"]
        & y["contact"]
        & ~y["fall"]
        & ~y["lost_lift"]
        & ~y["tipped"]
        & ~y["dropped"]
        & (
            y["settled_joint"]
            | (y["aligned_joint"] & y["stable"])
            | (y["first_region"] & y["supported_lift"])
        )
        & (p["miss"] <= 0.060)
        & (p["penetration"] <= 0.035)
    )
    assert np.isfinite(score).all()
    return ids, good, score


def effect_targets(y, axes, rows, ck):
    """Measured short response for the executed command, in canonical axes."""
    if axes.shape != (len(rows), 3, 3):
        raise ValueError("Pass one canonical basis per selected row")
    measured = np.column_stack(
        (
            rotate_vectors(y["effect_15"][rows, :6], axes),
            y["requested_held_lift"][rows],
            np.minimum(y["loaded_seconds"][rows], 3.0),
        )
    )
    return (torch.tensor(measured, dtype=torch.float32) - ck["em"]) / ck["es"]


def flow_error(error):
    return error[:, :-8].mean() + 0.4 * error[:, -8:].mean()


def fit(
    base,
    root,
    steps=600,
    seed=7601,
    *,
    her_weight=0.0,
    verify=True,
    destination="updated",
):
    if not 0 <= her_weight <= 1:
        raise ValueError("Invalid hindsight weight")
    folder = root / "train"
    assert (folder / "wrist_physics_errors.log").stat().st_size == 0
    ck = load(base / "response_flow.pt")
    p, y = read(folder / "pool.npz"), read(folder / "wrist.npz")
    assert ck["actor"] == str(y["checkpoint"]) == str(p["policy"])
    assert ck["profile"] == str(y["physics"]) == "weave" and int(y["command_dim"]) == 21
    assert ck["target"] == "request" and ck["condition"] == "full"
    hindsight.check_train(p)
    ids, good, score = labels(p, y)
    # Only compare informative pairs. We include unsuccessful alternatives, but
    # never invent an effect target for a request that had no contact event.
    winners = ids[
        np.arange(len(ids)), np.where(good[ids], score[ids], -np.inf).argmax(1)
    ]
    losers = ids[np.arange(len(ids)), score[ids].argmin(1)]
    keep = good[winners] & (score[winners] - score[losers] > 0.6)
    winners, losers = winners[keep], losers[keep]
    if len(winners) < 32:
        raise ValueError("Insufficient physical preference pairs")
    assert np.array_equal(p["case"][winners], p["case"][losers])
    assert np.all(y["valid_15"][winners])
    b = quarter(p["task"])
    x = torch.from_numpy(transform(p["clip"], b))
    code = (((x - ck["m"]) / ck["s"]).flatten(1) @ ck["B"]) / ck["scale"]
    ctx = model_context(p, ck)
    if not torch.equal(ctx[winners], ctx[losers]):
        raise ValueError("Mismatched task or object geometry in a preference pair")
    targets = effect_targets(y, b[winners], winners, ck)
    her_info = {}
    if her_weight:
        path = folder / "wrist.trace.npz"
        with np.load(path) as tape:
            data = hindsight.relabel(p, y, tape)
        n_proposed = len(data["rows"])
        if verify:
            data, observed, matches = hindsight.verified(root / "verify", p, y, data)
            effects = effect_targets(observed, quarter(data["task"]), matches, ck)
        else:
            effects = effect_targets(y, b[data["rows"]], data["rows"], ck)
        rows = data["rows"]
        hc = model_context(hindsight.context(p, data), ck)
        hu = torch.cat((code[rows], effects), 1).clamp(-5, 5)
        if not torch.isfinite(hu).all() or not torch.isfinite(hc).all():
            raise ValueError("Nonfinite relabeled sample")
        # Equal weight per original task, and keep the preference batches identical.
        groups = data["case"]
        hw = torch.tensor(1.0 / np.bincount(groups)[groups], dtype=torch.float32)
        rng = torch.Generator().manual_seed(seed + 101)
        # Cap the contribution of scarce hindsight data. Each distinct source
        # task gets at most twice the average weight of a preference winner.
        max_weight = her_weight
        her_weight = min(max_weight, 2 * len(np.unique(groups)) / len(winners))
        her_info = dict(
            weight=her_weight,
            max_weight=max_weight,
            candidates=n_proposed,
            replay_labels=digest(root / "verify/wrist.npz") if verify else None,
            trace=digest(path),
            rows=len(rows),
            cases=len(np.unique(groups)),
            kinds={
                str(k): int((data["kind"] == k).sum()) for k in np.unique(data["kind"])
            },
            log=[],
        )
        print("Hindsight examples", her_info, flush=True)
    # Both alternatives get the same desired postcondition. Their likelihood
    # contrast depends only on the motion dimensions, not success labels in u.
    win = torch.cat([code[winners], targets], 1).clamp(-5, 5)
    lose = torch.cat([code[losers], targets], 1).clamp(-5, 5)
    assert torch.isfinite(win).all() and torch.isfinite(lose).all()
    torch.manual_seed(seed)
    f = Flow(win.shape[1], len(ck["mu"]), ck.get("geom_dim", 0))
    f.load_state_dict(ck["state"])
    fixed = copy.deepcopy(f).requires_grad_(False).eval()
    optim = torch.optim.AdamW(f.parameters(), lr=0.00015, weight_decay=0.001)
    dec = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=0.00001)
    tasks = p["goal_id"][winners]
    weights = torch.tensor(1 / np.bincount(tasks)[tasks], dtype=torch.float32)
    log = []
    for step in range(steps):
        ix = torch.multinomial(weights, 96, replacement=True)
        eps = torch.randn_like(win[ix])
        time = torch.rand(len(ix), 1)
        u = torch.cat((win[ix], lose[ix]))
        v = u - eps.repeat(2, 1)
        t = time.repeat(2, 1)
        xt = eps.repeat(2, 1) + t * v
        c = ctx[winners][ix].repeat(2, 1)
        pred = f(xt, t, c)
        orig = fixed(xt, t, c)
        delta = ((pred - v).square() - (orig - v).square())[:, :-8].mean(-1)
        dw, dl = delta.chunk(2)
        rank = F.softplus(4 * (dw - dl)).mean()
        e = (pred[: len(ix)] - v[: len(ix)]).square()
        bc = flow_error(e)
        trust = (pred - orig).square().mean()
        loss = bc + 0.24 * rank + 2.5 * trust
        if her_weight:
            j = torch.multinomial(hw, 32, replacement=True, generator=rng)
            noise = torch.randn(hu[j].shape, generator=rng)
            ht = torch.rand(len(j), 1, generator=rng)
            hx = torch.lerp(noise, hu[j], ht)
            hp = f(hx, ht, hc[j])
            imitation = flow_error((hp - (hu[j] - noise)).square())
            retention = (hp - fixed(hx, ht, hc[j])).square().mean()
            loss = loss + her_weight * (imitation + 2.5 * retention)
            if step % 100 == 0 or step == steps - 1:
                her_info["log"].append([step, imitation.item(), retention.item()])
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(f.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        dec.step()
        if step % 100 == 0 or step == steps - 1:
            log.append(
                [step, float(bc.detach()), float(rank.detach()), float(trust.detach())]
            )
    # Keep the selector fixed. Compatible with generate.py for new tasks.
    out = root / destination
    out.mkdir(exist_ok=True)
    if her_weight:
        np.savez_compressed(out / "hindsight.npz", **data)
    meta = dict(
        parent=digest(base / "response_flow.pt"),
        actor=digest(Path(ck["actor"])),
        selector=digest(base / "effects.pt"),
        labels=digest(folder / "wrist.npz"),
        seed=seed,
        steps=steps,
        requests=len(x),
        contexts=len(ids),
        hindsight=her_info,
        pool=digest(folder / "pool.npz"),
        usable=int(good.sum()),
        pairs=len(winners),
        per_task=np.bincount(tasks, minlength=3).tolist(),
        log=log,
    )
    torch.save(dict(ck, state=f.state_dict(), update=meta), out / "response_flow.pt")
    (out / "effects.pt").write_bytes((base / "effects.pt").read_bytes())
    (out / "training.json").write_text(json.dumps(meta, indent=2))
    np.savez_compressed(
        out / "pairs.npz", winner=winners, loser=losers, score=score, accepted=good
    )
    print("feedback", meta, flush=True)


def propose(base, root, seed=812605):
    """One frozen proposal manifest, same noise and ranker pre/post, replays for all."""
    out = root / "test"
    out.mkdir(exist_ok=True)
    if (out / "wrist.npz").exists():
        raise FileExistsError("Already evaluated")
    splits = np.load("outputs/reference_pairs.npz")
    hosts = np.flatnonzero(splits["held"] & splits["active"].all(1))
    train = np.load(root / "train/pool.npz")["host"]
    assert (hosts // 5 % 5 == 0).all() and not np.intersect1d(
        hosts // 5, train // 5
    ).size
    z = initial(hosts)
    h, j, g, q, c, mass, clock = external(z, seed, "coverage")
    n = len(h)
    names = np.load("configs/links.npz")
    selector = load(base / "effects.pt")
    sets = [pretrained(c, mass, clock, Path("outputs/support01"), K, seed + 10, names)]
    for model in (base, root / "updated"):
        flow = load(model / "response_flow.pt")
        assert (
            flow["actor"] == selector["actor"]
            and flow["profile"] == selector["profile"] == "weave"
        )
        sets.append(physical_set(c, mass, clock, flow, K, seed + 3, names))
    # The original pretraining distribution is anchored to demonstration support.
    # The second and third arms sample without retrieval.
    picks = []
    invalid = []
    score = []
    for s in sets:
        pred = posterior(s, selector, n)
        picks.append(pred["prob"].argmax(1))
        invalid.append(pred["abstain"])
        score.append(pred["prob"])
    picks = np.stack(picks, 1)
    p = {}
    width = K * 3 + 1
    for key in (*TRANSFER, "task", "clock", "mass_ratio"):
        rows = [v[key].reshape(n, K, *v[key].shape[1:]) for v in sets]
        # Additional copy of the selected parent request estimates solver noise.
        repeat = rows[1][np.arange(n), picks[:, 1]][:, None]
        p[key] = np.concatenate(rows + [repeat], 1).reshape(
            n * width, *rows[0].shape[2:]
        )
    case = np.repeat(np.arange(n), width)
    lane = np.tile(np.arange(width), n)
    chosen = picks + np.arange(3) * K
    p.update(pack_external(z, h[case], g[case], q[case]))
    p.update(
        host=hosts[h[case]],
        case=case,
        lane=lane,
        mode_id=lane % K,
        goal_id=j[case],
        policy=np.asarray(selector["actor"]),
        split=np.full(len(case), 2, dtype=np.int64),
        film=(mass[case] == 1) & (lane[:, None] == chosen[case]).any(1),
    )
    assert p["active"].all() and len(case) <= 8192 and np.isfinite(p["clip"]).all()
    np.savez(out / "pool.npz", **p)
    np.savez(
        out / "decisions.npz",
        pick=chosen,
        reject=np.stack(invalid, 1),
        prob=np.stack(score, 1),
        seed=seed,
        methods=["anchor", "parent", "updated"],
    )
    (out / "precommit.sha256").write_text(
        "".join(
            digest(out / k) + "  " + k + "\n" for k in ("pool.npz", "decisions.npz")
        )
    )
    print(
        "precommitted",
        n,
        "test tasks",
        len(hosts),
        "hosts",
        len(case),
        "physical episodes",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--base", type=Path, default=Path("outputs/pilot_v2/refreshed"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    fit(args.base, args.root)
    propose(args.base, args.root)
