"""Prepare paired rollout-only physical trials without consulting reference goals."""

import argparse
from pathlib import Path

import numpy as np
import torch
from campaign import pack_external
from feedback_cycle import digest
from generate import TRANSFER, load, physical_set, posterior
from trial import external


def starts(archive, inputs, split):
    with (
        np.load(inputs / "bank.npz") as b,
        np.load(inputs / "reference_pairs.npz") as r,
        np.load(archive) as raw,
    ):
        if digest(archive) != str(b["motion_sha256"]) or digest(
            inputs / "bank.npz"
        ) != str(r["bank_sha"]):
            raise ValueError("Rollout archive / bank / split mismatch")
        np.testing.assert_array_equal(b["motion_names"], raw["motion_names"])
        fam = b["family"]
        ids = np.flatnonzero(
            r["active"].all(1) & (fam % 5 > 1 if split == 0 else fam % 5 == 0)
        )
        i = (raw["motion_lengths"].cumsum() - raw["motion_lengths"])[ids]
        z = {
            k: raw[k][i]
            for k in (
                "joint_pos",
                "joint_vel",
                "object_pos_w",
                "object_quat_w",
                "object_lin_vel_w",
                "object_ang_vel_w",
            )
        }
        for field in ("pos", "quat", "lin_vel", "ang_vel"):
            z["root_" + field + "_w"] = raw["body_" + field + "_w"][i, 0]
    return ids, fam[ids], z


def prepare(root, base, archive, inputs, test=False, k=4):
    split = 2 if test else 0
    d = root / ("test" if test else "train")
    d.mkdir(parents=True, exist_ok=False)
    seed = 812605 if test else 261228
    host, family, z = starts(archive, inputs, split)
    if test:
        tr = np.load(root / "train/pool.npz")
        if np.intersect1d(family, tr["family"]).size:
            raise ValueError("Overlapping training families")
    h, j, g, q, c, mass, clock = external(z, seed, "coverage" if test else "curriculum")
    head = load(base / "effects.pt")
    paths = [root / "control", root / "updated"] if test else [base]
    curves = []
    picks = []
    blocked = []
    names = np.load("configs/links.npz")
    for folder in paths:
        flow = load(folder / "response_flow.pt")
        assert (
            flow["actor"] == head["actor"]
            and flow["profile"] == head["profile"] == "weave"
        )
        s = physical_set(c, mass, clock, flow, k, seed + 1, names)
        pred = posterior(s, head, len(h))
        picks.append(pred["prob"].argmax(1))
        blocked.append(pred["abstain"])
        curves.append(s)
    width = k * len(paths) + int(test)
    case = np.repeat(np.arange(len(h)), width)
    lane = np.tile(np.arange(width), len(h))
    p = {}
    for key in (*TRANSFER, "task", "mass_ratio", "clock", "predicted_response"):
        xs = [s[key].reshape(len(h), k, *s[key].shape[1:]) for s in curves]
        if test:
            xs.append(xs[0][np.arange(len(h)), picks[0]][:, None])
        p[key] = np.concatenate(xs, axis=1).reshape(len(case), *xs[0].shape[2:])
    p.update(pack_external(z, h[case], g[case], q[case]))
    p.update(
        host=host[h[case]],
        family=family[h[case]],
        split=np.full_like(case, split),
        case=case,
        lane=lane,
        mode_id=lane % k,
        goal_id=j[case],
        policy=np.asarray(head["actor"]),
        archive_sha=np.asarray(digest(archive)),
    )
    np.savez(d / "pool.npz", **p)
    np.savez(
        d / "choices.npz",
        pick=np.stack(picks, 1) + np.arange(len(paths)) * k,
        blocked=np.stack(blocked, 1),
        seed=seed,
        k=k,
    )
    (d / "precommit.sha256").write_text(
        "".join(digest(d / f) + "  " + f + "\n" for f in ("pool.npz", "choices.npz"))
    )
    print(d, len(host), "starts", len(h), "tasks", len(case), "episodes", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("--base", type=Path, default=Path("outputs/geom28/updated"))
    a.add_argument(
        "--archive",
        type=Path,
        default=Path("../weave24/newrl/data/weave/smalltable_rollout.npz"),
    )
    a.add_argument("--inputs", type=Path, default=Path("outputs/rollout4/inputs"))
    a.add_argument("--test", action="store_true")
    args = a.parse_args()
    torch.set_num_threads(3)
    prepare(**vars(args))
