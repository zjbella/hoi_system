"""Update the actor-specific scorer and generator from verified physics data."""

import argparse
import json
from pathlib import Path

import intent_execution
import intent_flow
import intent_score
import numpy as np
import torch
from feedback_cycle import digest
from generate import load
from hindsight import check_train
from intent_replay import check
from outcomes import read


def load_train(parent, root):
    dirs = [parent / "train", root / "replay", parent / "verify"]
    sets = [check(d) for d in dirs]
    base, y = sets[0]
    info = read(dirs[1] / "choices.npz")
    assert info["source_sha"] == digest(dirs[0] / "pool.npz") and info[
        "feedback_sha"
    ] == digest(dirs[0] / "wrist.npz")
    for p, y in sets:
        check_train(p)
        if p is base:
            continue
        rows = p.get("source", p.get("source_row"))
        for k in [
            "clip",
            "center",
            "arm",
            "path",
            "clock",
            "family",
            "mass_ratio",
            "host",
        ]:
            np.testing.assert_array_equal(p[k], base[k][rows])
        np.testing.assert_array_equal(p["task"][:, :-9], base["task"][rows, :-9])
    replay, obs = sets[1]
    sel = replay["kind"] == "pull_probe"
    pull = (
        {k: v[sel] if v.ndim else v for k, v in replay.items()},
        {k: v[sel] if v.ndim else v for k, v in obs.items()},
    )
    return sets, [sets[0], pull], dirs


def train(root, parent, execution_only=False):
    sets, control, dirs = load_train(parent, root)
    base = parent / "updated"
    flow = load(base / "response_flow.pt")
    scorer = load(base / "effects.pt")
    assert (
        flow["actor"] == scorer["actor"] == str(sets[0][0]["policy"])
        and flow["profile"] == scorer["profile"] == "weave"
    )
    out = root / "updated"
    groups = [(p, y, d / "wrist.trace.npz") for (p, y), d in zip(sets, dirs)]
    if execution_only:
        info = json.loads((out / "training.json").read_text())
        assert info["actor"] == digest(Path(flow["actor"]))
        assert info["labels"] == [digest(d / "wrist.npz") for d in dirs]
        readout(out, groups, info)
        return
    out.mkdir()
    info = dict(
        parent=digest(base / "response_flow.pt"),
        actor=digest(Path(flow["actor"])),
        labels=[digest(d / "wrist.npz") for d in dirs],
    )
    for name, s in [("no_her", control), ("effects", sets)]:
        head = intent_score.train(scorer, s)
        torch.save(head, out / (name + ".pt"))
        info[name] = {
            k: v for k, v in head["rerank"].items() if k not in ("states", "mu", "sd")
        }
        print(name, info[name], flush=True)
    ck = intent_flow.fit(flow, groups)
    torch.save(ck, out / "response_flow.pt")
    info["flow"] = ck["intent_training"]
    print(info["flow"], flush=True)
    readout(out, groups, info)


def readout(out, groups, info):
    head = intent_execution.fit(groups)
    head["actor_sha"] = info["actor"]
    torch.save(head, out / "execution.pt")
    info["execution"] = {k: head[k] for k in ("rows", "partial", "actor_sha")}
    print("execution", info["execution"], flush=True)
    (out / "training.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--parent", type=Path, default=Path("outputs/her28"))
    p.add_argument("--execution-only", action="store_true")
    torch.set_num_threads(3)
    train(**vars(p.parse_args()))
