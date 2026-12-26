"""Diagnostics only. Compare exact input reflections and physical mirrored resets."""

import json
import torch


def run_probe(env, policy, actor, req, out):
    n = 210
    assert req.total == n * 2
    td = env.reset()
    data = []

    def rms(x):
        return round(float(x.float().square().mean().sqrt()), 7)

    for step in range(21):
        pred = actor(td.clone())
        a = pred["action"]
        y = policy.act_transform(a[:n])
        if step in (0, 1, 2, 5, 10, 20):
            mirrored = td.clone()
            row = {
                "step": step,
                "actual_rms": rms(a[:n]),
                "physical_action_gap": rms(a[n:] - y),
            }
            for k, transform in policy.obs_transforms.items():
                if k not in td:
                    continue
                x = td[k]
                m = transform(x)
                torch.testing.assert_close(transform(m), x, atol=1e-6, rtol=0.0)
                row[k + "_input"] = rms(x[:n])
                row[k + "_mirror_gap"] = rms(m[:n] - x[n:])
                mirrored[k] = m
            p = actor(mirrored)["action"]
            row["synthetic_action_gap"] = rms(p[:n] - y)
            row["relative_gap"] = row["synthetic_action_gap"] / max(
                row["actual_rms"], 1e-7
            )
            row["exact_repeat"] = rms(actor(td.clone())["action"] - a)
            print("mirror probe", row, flush=True)
            data.append(row)
        if step < 20:
            # Keep the second lane on the mirrored action of the first, even if its own prediction differs.
            pred["action"][n:] = y
            tr, td = env.step_and_maybe_reset(pred)
            assert not tr["next", "done"].any()
    (out / "mirror.json").write_text(json.dumps(data, indent=2))
