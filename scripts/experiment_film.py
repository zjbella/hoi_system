"""Render traces in dataset order. No filter on success or candidate quality."""

import argparse
from pathlib import Path
import numpy as np
from film import real, render, reference, pairs, names


def read(path):
    xs, meta = real(path)
    return xs, {k: meta[k] for k in meta.files if k not in ("state", "force", "patch")}


def physics():
    roots = [Path("outputs") / ("factor6" + s) for s in ("", "_consistent", "_weave")]
    traces = [read(d / "wrist.trace.npz") for d in roots]
    titles = [
        "0.20 kg / old inertia",
        "0.20 kg / matched inertia",
        "1.27 kg / WEAVE profile",
    ]
    z = traces[0][1]
    for _, a in traces:
        np.testing.assert_array_equal(z["rows"], a["rows"])
        np.testing.assert_allclose(z["goal"], a["goal"])
    for j, h in enumerate(z["host"]):
        lanes = [x[j] for x, _ in traces]
        for x, g in lanes:
            np.testing.assert_allclose(x[0], lanes[0][0][0], atol=0.0001)
        yield (
            h,
            titles,
            lanes,
            z["clock"][j],
            f"{'Horizontal' if z['goal_id'][j] == 0 else 'Lift'} / C{z['mode_id'][j]}",
        )


def transfer(trace, modes=(0, 4)):
    xs, z = read(trace)
    assert np.all(z["mass_ratio"] == 1)
    for h in np.unique(z["host"]):
        idx = np.where(z["host"] == h)[0]
        keys = {(int(z["mode_id"][i]), int(z["goal_id"][i])): i for i in idx}
        assert len(keys) >= 4
        lanes = [xs[keys[s, g]] for s in modes for g in (0, 1)]
        for x, g in lanes:
            np.testing.assert_allclose(x[0], lanes[0][0][0], atol=0.0001)
        yield (
            h,
            [f"C{s} | {g}" for s in modes for g in ("Horizontal", "Lift")],
            lanes,
            z["clock"][idx[0]],
            "Same mode / new goal",
        )


def native(trace, others, scope):
    records = [read(t) for t in [trace, *others]]
    _, z = records[0]
    for i, h in enumerate(z["host"]):
        if scope == "single" and (h % 5 or pairs["active"][h].sum() != 1):
            continue
        if scope == "dual" and not (
            pairs["held"][h]
            and pairs["active"][h].all()
            and pairs["active"][pairs["donors"][h, 0]].all()
        ):
            continue
        if scope == "v00" and not str(names[h]).removesuffix("__policy_rollout").endswith("_v00"):
            continue
        target = records[0][0][i][1]
        # Recover the median reference frame even for an early teacher termination.
        first = reference(h, 10000)
        pos = np.linalg.norm(first[:, 60:63] - target[:3], axis=-1)
        ori = 1 - np.abs(first[:, 63:67] @ target[3:])
        n = (pos + ori).argmin() + 1
        assert pos[n - 1] < 1e-4 and ori[n - 1] < 1e-5
        lanes = [(first[:n], target)]
        for xs, a in records:
            assert a["host"][i] == h
            np.testing.assert_allclose(a["goal"][i], target, atol=1e-4)
            lanes.append(xs[i])
        titles = ["Reference"] + [
            k.parent.name.replace("_", " ") for k in [trace, *others]
        ]
        note = "two hands" if pairs["active"][h].all() else "one hand"
        yield h, titles, lanes, z["clock"][i], note


def compare(trace, lanes, titles):
    xs, z = read(trace)
    for h in np.unique(z["host"]):
        ix = np.where(z["host"] == h)[0]
        keys = {int(z["lane"][i]): i for i in ix}
        cases = [xs[keys[a]] for a in lanes]
        for x, g in cases:
            np.testing.assert_allclose(x[0], cases[0][0][0], atol=0.0001)
            np.testing.assert_allclose(g, cases[0][1], atol=0.0001)
        yield h, titles, cases, z["clock"][ix[0]], "matched start / goal"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["physics", "transfer", "native", "compare"])
    ap.add_argument("name")
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--scope", choices=["all", "single", "dual", "v00"], default="all")
    ap.add_argument("--step", type=int, choices=[1, 2, 5], default=2)
    ap.add_argument("--modes", nargs=2, type=int, default=(0, 4))
    ap.add_argument("--lanes", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--titles", nargs="+", default=["Native A", "Donor B", "Generated"])
    args = ap.parse_args()
    if args.kind == "physics":
        data = physics()
    elif args.kind == "transfer":
        data = transfer(args.files[0], args.modes)
    elif args.kind == "native":
        data = native(args.files[0], args.files[1:], args.scope)
    else:
        data = compare(args.files[0], args.lanes, args.titles)
    render(
        Path("outputs/films") / (args.name + ".mp4"), data, args.step, show_goal=True
    )
