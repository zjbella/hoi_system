"""Run with scripts/env.sh after precommitting the intent test pool."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from effect_flow import sample
from generate import load
from hindsight import check_train
from intent_execution import predict
from intent_flow import context, init, intent_for
from outcomes import axes, infer, read


def shared_noise(root):
    ck = load(root / "updated/response_flow.pt")
    parent = load(Path("outputs/her28/updated/response_flow.pt"))
    s = load(root / "updated/effects.pt")
    p = read(root / "test/pool.npz")
    with np.testing.assert_raises(ValueError):
        check_train(p)
    torch.manual_seed(171)
    warm, old = init(parent)
    n = 8
    time = torch.rand(n, 1)
    u = torch.randn(n, 44)
    c = torch.randn(n, len(ck["mu"]) + 1027)
    prior = old(u, time, c)
    start = warm(
        torch.cat([u, torch.randn(n, 12)], 1),
        time,
        context(c, torch.randn(n, 7), torch.ones(n, 1)),
    )
    torch.testing.assert_close(prior, start[:, :44], atol=1e-5, rtol=1e-5)
    assert (start[:, 44:] == 0).all()
    # Hold terminal goal, Gaussian draws, pose AND command fixed.
    r = np.flatnonzero((p["goal_id"] == 0) & (p["lane"] == 9))
    sel = np.tile(r, 3)
    t = p["task"][sel]
    axis = axes(t)[:, :, 0]
    vec = np.zeros((len(sel), 7), "f")
    vec[: len(r), :3] = axis[: len(r)] * 0.20
    vec[len(r) : len(r) * 2, :3] = -axis[: len(r)] * 0.20
    vec[len(r) * 2 :, 2] = 0.32
    vec[len(r) * 2 :, 6] = 0.3

    def generate(flow, **kw):
        return sample(
            t,
            p["mass_ratio"][sel],
            p["clock"][sel],
            flow,
            k=8,
            seed=29,
            noise_group=sel,
            **kw,
        )

    for v in [vec[:, :5], vec * np.nan]:
        with np.testing.assert_raises(ValueError):
            intent_for(t, v)
    with np.testing.assert_raises(ValueError):
        generate(parent, intent=vec)
    clip = p["clip"][sel]
    x, post = generate(ck, fixed_clip=clip, intent=vec, full_response=True)
    np.testing.assert_array_equal(x, np.repeat(clip, 8, axis=0))
    assert np.isfinite(post).all()
    same = generate(ck, fixed_clip=clip, intent=vec)[1]
    np.testing.assert_array_equal(post[:, :8], same)
    v = post.reshape(len(sel), 8, 20).mean(1)
    signed = np.c_[(v[:, 8:11] * axis).sum(1), v[:, 10], v[:, 6]].reshape(3, len(r), 3)
    print(
        "Fixed goal, fixed clip intent probe. Median forward, z, held (m):",
        np.median(signed, axis=1),
    )
    print(
        "Push > pull forward, lift > push z:",
        (signed[0, :, 0] > signed[1, :, 0]).mean(),
        (signed[2, :, 1] > signed[0, :, 1]).mean(),
    )
    assert abs(signed[0] - signed[1]).max() > 1e-4
    # No outcome labels, ids or generated responses allowed as scorer inputs.
    data = {k: p[k][r] for k in ("task", "center", "arm", "clock", "mass_ratio")}
    a = infer(data, s)["success_prob"]
    b = infer(
        dict(data, family=p["family"][r] + 77, forecast=np.zeros((len(r), 20))), s
    )["success_prob"]
    np.testing.assert_array_equal(a, b)
    assert (a >= 0).all() and (a <= 1).all()
    head = load(root / "updated/execution.pt")
    pred = predict(data, head)
    np.testing.assert_array_equal(
        pred, predict(dict(data, intent=vec[: len(r)], forecast=post[: len(r)]), head)
    )
    assert pred.shape == (len(r), 20) and np.isfinite(pred).all()
    assert (pred[:, 6:8] >= 0).all()
    np.savez(
        root / "probe.npz", rows=sel, command=vec, mean_prediction=v, signed=signed
    )
    print(
        "PASS warm start, legacy keys, fixed clip, seed matching, scorer inputs, split"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    torch.set_num_threads(3)
    shared_noise(parser.parse_args().root)
