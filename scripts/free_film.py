"""Complete interventions for explicit steady starts, including failed rollouts."""

import argparse
from pathlib import Path

import numpy as np
from contact_panel import ContactPanel, contact_trace
from film import real, render
from free_trial import LABELS, NOMINAL, fixture
from trial_film import decode


def scenes(d, actor, mode, panel):
    p = np.load(d / "pool.npz")
    if mode == "external":
        # Play every task once, in the original order, using only the selected
        # candidate. No extra lanes from the controlled request swap matrix.
        states, setups, goals = fixture()
        assert str(np.load(d / (actor + ".npz"))["applied_actor"]) == "torchscript"
        assert not p["abstain"].any()
        np.testing.assert_allclose(p["goal"], states["goal_pos_w"])
        np.testing.assert_allclose(p["quat"], states["goal_quat_w"])
        np.testing.assert_allclose(
            p["mass_ratio"] * NOMINAL, states["mass_kg"], atol=1e-5
        )
        x, z = real(d / (actor + ".trace.npz"))
        tactile = contact_trace(z)
        np.testing.assert_array_equal(z["rows"], np.arange(27))
        for keys in np.arange(27).reshape(9, 3):
            np.testing.assert_array_equal(goals[keys], np.arange(3))
            i = keys[0]
            lanes = [x[k] for k in keys]
            for a, _ in lanes:
                np.testing.assert_allclose(a[0], lanes[0][0][0], atol=1e-4)
            panel.append([(tactile, k, p["center"][k]) for k in keys])
            note = f"{p['mass_ratio'][i] * NOMINAL:.2f} kg  /  top 1 only"
            yield (
                setups[i],
                ["Goal = " + LABELS[k] for k in range(3)],
                lanes,
                int(p["clock"][i]),
                note,
            )
        return
    lookup = np.arange(81).reshape(9, 3, 3)
    setups = p["setup"]
    sources = p["mode_id"]
    goals = p["goal_id"]
    if mode == "generated":
        clip = p["clip"]
        origin = p["reset_object_pos_w"]
        q = p["reset_object_quat_w"]
        target = np.concatenate([p["goal"], p["quat"]], -1)
    else:
        x, z = real(d / (actor + ".trace.npz"))
        np.testing.assert_array_equal(z["rows"], np.arange(81))
        tactile = contact_trace(z)
        centers = p["center"]
    for matrix in lookup:
        groups = (
            [matrix.diagonal()]
            if mode in ("generated", "selected")
            else (matrix if mode == "fix_goal" else matrix.T)
        )
        for keys in groups:
            first = keys[0]
            i = setups[first]
            mass = p["mass_ratio"][first] * NOMINAL
            note = f"{mass:.2f} kg"
            if mode == "fix_goal":
                assert np.ptp(goals[keys]) == 0
                note += "  /  goal = " + LABELS[goals[first]]
            if mode == "fix_mode":
                assert np.ptp(sources[keys]) == 0
                note += "  /  cue from " + LABELS[sources[first]]
            if mode == "selected":
                note += "  /  selected"
            if mode == "generated":
                note += "  /  no physics"
            names = [
                ("Cue for " if mode == "fix_goal" else "Goal = ") + LABELS[k]
                for k in range(3)
            ]
            if mode == "generated":
                lanes = [(decode(clip[k], origin[k], q[k]), target[k]) for k in keys]
            else:
                lanes = [x[k] for k in keys]
                for a, b in lanes:
                    np.testing.assert_allclose(a[0], lanes[0][0][0], atol=1e-4)
                panel.append([(tactile, k, centers[k]) for k in keys])
            yield i, names, lanes, 45 if mode == "generated" else 165, note


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("directory", type=Path)
    ap.add_argument(
        "--mode",
        default="selected",
        choices=("selected", "fix_goal", "fix_mode", "generated", "external"),
    )
    ap.add_argument("--step", default=2, type=int, choices=[1, 2, 5])
    ap.add_argument("--actor", default="program")
    cfg = ap.parse_args()
    panel = None if cfg.mode == "generated" else ContactPanel()
    render(
        Path("outputs/films") / (cfg.name + ".mp4"),
        scenes(cfg.directory, cfg.actor, cfg.mode, panel),
        cfg.step if panel else 5,
        True,
        panel=panel,
        scene_name=lambda i: f"Setup {i + 1}",
    )
