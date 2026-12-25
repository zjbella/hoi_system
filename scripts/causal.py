"""Matched conditional-flow ablations with common random numbers.

For each start, exactly the same eight Gaussian latents are used with all six
(goal,mass) combinations. Each branch predicts its own 8 clips. The ablated
variable is removed from training AND sampling. Geometry and learned ranking
are fixed before any Isaac evaluation. Only the input to the generator changes;
the policy always sees the true task.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from campaign import initial, pack_external
from effect_flow import fit, load_groups
from generate import load, physical_set, posterior
from outcomes import summarize
from trial import external
from trial_report import cluster, verify

K = 8
METHODS = ("no_goal", "no_mass", "no_effect", "full")
SOURCES = ("requested", "realized", "mixture")
METRICS = (
    "contact",
    "first_region",
    "settled_request",
    "settled_joint",
    "quiet_end",
    "joint",
    "first_joint",
    "stable",
    "end_stable",
    "partial",
    "height_only",
    "retained_lift",
    "supported_lift",
    "end_supported",
    "end_high",
    "dropped",
    "tipped",
    "yaw_miss",
    "lost_lift",
    "fall",
)


def train(d, actor):
    base = load(d / "model/response_flow.pt")
    pairs = load_groups([d / "factor", d / "support"], actor, "request")
    assert base["target"] == "request"
    for name in METHODS[:-1]:
        f = d / name / "response_flow.pt"
        if not f.is_file():
            ck = fit(
                pairs,
                steps=base["steps"],
                seed=base["seed"],
                target="request",
                condition=name if name != "no_effect" else "full",
                effect_loss=0.0 if name == "no_effect" else 0.40,
            )
            assert ck["count"] == base["count"] and ck["actor"] == base["actor"]
            f.parent.mkdir(exist_ok=True)
            torch.save(ck, f)
        else:
            ck = load(f)
        for key in ("B", "scale", "m", "s"):
            torch.testing.assert_close(ck[key], base[key], atol=0.0001, rtol=0.0001)
        print("Matched", name, ck["count"])


def train_sources(d, actor, groups):
    """Equal-budget comparison on exactly the same physical experiences."""
    base = load(d / "model/response_flow.pt")
    pairs = load_groups(groups, actor, "realized")
    for name in SOURCES:
        f = d / name / "response_flow.pt"
        if not f.is_file():
            ck = fit(
                pairs,
                steps=base["steps"],
                seed=base["seed"],
                target=("request" if name == "requested" else name),
            )
            f.parent.mkdir(exist_ok=True)
            torch.save(ck, f)
        else:
            ck = load(f)
        if name == "requested":
            count = ck["count"]
            mu = ck["mu"]
        assert ck["actor"] == base["actor"]
        assert ck["count"] == count * (2 if name == "mixture" else 1)
        # A PCA axis can flip sign without changing its subspace. Check the raw part.
        torch.testing.assert_close(ck["mu"][:-8], mu[:-8], atol=1e-4, rtol=1e-4)
        print(name, ck["count"], flush=True)


def choices(d, out, seed, variant, methods=METHODS):
    if (out / "pool.npz").is_file():
        raise FileExistsError(out)
    p = np.load(d / "factor/pool.npz")
    ix = np.where(
        (p["lane"] == 0)
        & (p["goal_id"] == 0)
        & (p["mass_ratio"] == 1)
        & (p["split"] > 0)
    )[0]
    host = p["host"][ix]
    split = p["split"][ix]
    assert len(host) == len(np.unique(host))
    z = initial(host)
    h, j, g, q, c, mass, clock = external(z, seed, variant)
    n = len(h)
    selector = load(d / "model/effects.pt")
    fresh = load(d / "refreshed/effects.pt")
    links = np.load("configs/links.npz")
    sets = []
    stored = {
        "methods": np.asarray(methods),
        "profile": np.asarray(selector["profile"]),
        "seed": np.asarray(seed),
    }
    for b, name in enumerate(methods):
        ck = load(d / ("model" if name == "full" else name) / "response_flow.pt")
        assert ck["actor"] == selector["actor"] == fresh["actor"]
        assert ck["profile"] == selector["profile"] == fresh["profile"]
        s = physical_set(c, mass, clock, ck, K, seed + 1, links, noise_group=h)
        # These are true causal controls: holding noise, state and mass fixed
        # makes every generated hand command independent of the omitted input.
        a = s["detail"].reshape(len(host), 3, 2, K, -1)
        if name == "no_goal":
            np.testing.assert_allclose(
                a[:, 1:], np.broadcast_to(a[:, :1], a[:, 1:].shape), atol=1.0e-5
            )
        if name == "no_mass":
            np.testing.assert_allclose(a[:, :, 0], a[:, :, 1], atol=1.0e-5)
        sets.append(s)
        for key, ranker in [("original", selector), ("refreshed", fresh)]:
            f = posterior(s, ranker, n)
            stored[name + "_" + key] = b * K + f["prob"].argmax(1)
            stored[name + "_" + key + "_prob"] = f["prob"]
            if key == "refreshed":
                stored[name + "_abstain"] = f["abstain"]
                stored[name + "_events"] = f["events"]
        stored[name + "_geometry"] = b * K + s["quality"].reshape(n, K).argmax(1)
        print(name, "unsupported", int(f["abstain"].sum()), "of", n)
    k = K * len(sets)
    p = {
        key: np.concatenate(
            [s[key].reshape(n, K, *s[key].shape[1:]) for s in sets], 1
        ).reshape(-1, *sets[0][key].shape[1:])
        for key in sets[0]
    }
    lane = np.tile(np.arange(k), n)
    case = np.repeat(np.arange(n), k)
    p.update(pack_external(z, h[case], g[case], q[case]))
    p.update(
        host=host[h[case]],
        split=split[h[case]],
        lane=lane,
        case=case,
        goal_id=j[case],
        mode_id=lane % K,
        policy=np.asarray(selector["actor"]),
    )
    lanes = np.stack([stored[method + "_refreshed"] for method in methods], axis=1)
    p["film"] = (
        (p["split"] == 2)
        & (p["mass_ratio"] == 1)
        & (lane[:, None] == lanes[case]).any(1)
    )
    assert len(lane) <= 8192 and np.isfinite(p["clip"]).all()
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "pool.npz", **p)
    np.savez(out / "decisions.npz", **stored)
    (out / "precommit.sha256").write_text(
        "".join(
            hashlib.sha256((out / f).read_bytes()).hexdigest() + "  " + f + "\n"
            for f in ("pool.npz", "decisions.npz")
        )
    )
    print("Precommitted", len(lane), "trial lanes", p["film"].sum(), "film lanes")


def report(out, actor):
    p, y, a = verify(out, actor)
    methods = tuple(a["methods"].tolist())
    base_method = "full" if "full" in methods else "requested"
    ids = np.arange(len(p["host"])).reshape(-1, len(methods) * K)
    row = ids[:, 0]
    cases = np.arange(len(row))
    assert np.all(p["case"][ids] == cases[:, None])
    stats = {}

    def pick(name, ranker):
        if ranker == "uniform":
            b = methods.index(name)
            return ids[:, b * K : (b + 1) * K]
        return ids[cases, a[name + "_" + ranker]]

    for s, split in [(1, "val"), (2, "held")]:
        base = p["split"][row] == s
        groups = {"all": base}
        groups.update(
            {
                key: base & (p["goal_id"][row] == j)
                for j, key in enumerate(("horizontal", "lift", "turn"))
            }
        )
        for kg in np.unique(p["mass_ratio"]):
            groups[f"lift_mass_{kg:.2f}"] = groups["lift"] & (
                p["mass_ratio"][row] == kg
            )
        stats[split] = {}
        for label, ok in groups.items():
            n = int(ok.sum())
            subset = {"n": n, "methods": {}, "contrasts": {}}
            family = p["host"][row[ok]] // 5
            for ranker in ("uniform", "geometry", "original", "refreshed"):
                for name in methods:
                    ix = pick(name, ranker)[ok]
                    key = name + "_" + ranker
                    subset["methods"][key] = summarize(y, ix)
                    if name != base_method and ranker in ("uniform", "refreshed"):
                        z = pick(base_method, ranker)[ok]
                        subset["contrasts"][base_method + " vs " + key] = {
                            m: cluster(
                                y[m][z].reshape(n, -1).mean(1),
                                y[m][ix].reshape(n, -1).mean(1),
                                family,
                            )
                            for m in METRICS
                            if m in y
                        }
            if label == "all":
                print(split, "cases", n, "joint/stable/first/partial")
                for k, v in subset["methods"].items():
                    print(
                        k,
                        *(
                            round(v[m] * 100, 1)
                            for m in ("joint", "stable", "first_joint", "partial")
                        ),
                    )
            stats[split][label] = subset
    (out / (actor + "_ablations.json")).write_text(
        json.dumps(stats, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("--actor", default="program")
    ap.add_argument("--seed", type=int, default=1447)
    ap.add_argument("--variant", choices=("transfer", "oblique"), default="transfer")
    ap.add_argument("--report", action="store_true")
    ap.add_argument(
        "--sources",
        type=Path,
        nargs="+",
        help="Synchronized physical request and response groups",
    )
    args = ap.parse_args()
    torch.set_num_threads(3)
    out = args.base / (("sources_" if args.sources else "causal_") + args.variant)
    if args.report:
        report(out, args.actor)
    elif args.sources:
        train_sources(args.base, args.actor, args.sources)
        choices(args.base, out, args.seed, args.variant, SOURCES)
    else:
        train(args.base, args.actor)
        choices(args.base, out, args.seed, args.variant)
