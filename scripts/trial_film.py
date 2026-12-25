"""Uncut trial and generator videos. Rows chosen by task and proposal-time choices only."""

import argparse
from pathlib import Path

import numpy as np
from film import real, render
from scipy.spatial.transform import Rotation

LABELS = ("Horizontal goal", "Lift goal", "Yaw goal")
TITLES = {
    "no_goal_refreshed": "No goal in flow",
    "no_mass_refreshed": "No mass in flow",
    "no_effect_refreshed": "No effect loss",
    "full_refreshed": "Full flow",
    "requested_refreshed": "Requested clips",
    "realized_refreshed": "Executed clips",
    "mixture_refreshed": "Combined data",
    "rule": "Goal rule",
    "first": "Fixed C0",
    "fixed_effects": "Fixed | selector",
    "anchor_effects": "Prior | selector",
    "response_effects": "Flow R1",
    "response_geometric": "Flow | geometry",
    "union_effects": "Pooled proposals",
    "updated_effects": "Flow R2",
}


def decode(x, o, q):
    """Open-loop learned poses. Restore world coordinates; no physics corrections."""
    R = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()

    def pos(z):
        return z @ R.T + o

    def restore(z):
        a, b = z[:, :3], z[:, 3:]
        m = R @ np.stack([a, b, np.cross(a, b)], axis=2)
        return Rotation.from_matrix(m).as_quat()[:, [3, 0, 1, 2]]

    state = np.column_stack(
        [
            pos(x[:, 53:56]),
            restore(x[:, 56:62]),
            x[:, :53],
            pos(x[:, 62:65]),
            restore(x[:, 65:71]),
        ]
    )
    np.testing.assert_allclose(
        state[:10, 60:63], np.repeat(o[None], 10, axis=0), atol=1e-5
    )
    # Expand samples in time only; display the 13 original poses at 10 Hz.
    return np.repeat(state, 5, axis=0)[:61]


def scenes(d, actor, goals, open_loop, methods, panel=None):
    p = np.load(d / "pool.npz")
    a = np.load(d / "decisions.npz")
    if open_loop:
        x = p["clip"]
        oq = p["reset_object_quat_w"]
        op = p["reset_object_pos_w"]
    else:
        states, z = real(d / (actor + ".trace.npz"))
        traces = {int(key): v for key, v in zip(z["rows"], states)}
        assert np.array_equal(np.flatnonzero(p["film"]), z["rows"])
        if panel:
            from contact_panel import contact_trace

            tactile = contact_trace(z)
            which = {int(row): i for i, row in enumerate(z["rows"])}
            centers = p["center"]
    width = int(p["lane"].max()) + 1
    j = p["goal_id"]
    indices = np.flatnonzero(p["film"] & np.isin(j, goals))
    assert len(indices)
    case = p["case"]
    host = p["host"]
    target = np.column_stack((p["goal"], p["quat"]))
    for i in np.unique(case[indices]):
        row = i * width
        keys = [row + int(a[name][i]) for name in methods]
        title = [
            f"{TITLES[name]}  |  {key % width}" for key, name in zip(keys, methods)
        ]
        lanes = []
        for key in keys:
            if open_loop:
                lanes.append((decode(x[key], op[key], oq[key]), target[key]))
            else:
                v, g = traces[key]
                np.testing.assert_allclose(target[key], g, atol=0.0001)
                if lanes:
                    np.testing.assert_allclose(v[0], lanes[0][0][0], atol=0.0001)
                lanes.append((v, g))
        if panel:
            panel.append([(tactile, which[key], centers[key]) for key in keys])
        tag = "Generated | no physics" if open_loop else "Isaac Lab"
        yield (
            int(host[row]),
            title,
            lanes,
            45 if open_loop else 165,
            f"{tag}  /  {LABELS[j[row]]}",
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("directory", type=Path)
    ap.add_argument("--actor", default="wrist")
    ap.add_argument("--goals", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--open-loop", action="store_true")
    ap.add_argument(
        "--methods",
        nargs="+",
        choices=list(TITLES),
        default=["rule", "anchor_effects", "response_effects", "union_effects"],
    )
    ap.add_argument("--step", type=int, default=2, choices=[1, 2, 5])
    ap.add_argument(
        "--causal",
        action="store_true",
        help="Compare the four generators using a common refreshed selector.",
    )
    ap.add_argument("--contacts", action="store_true")
    args = ap.parse_args()
    panel = None
    if args.contacts:
        if args.open_loop:
            ap.error("Force sensors are available only in executed trajectories")
        from contact_panel import ContactPanel

        panel = ContactPanel()
    if (
        "union_effects" in args.methods
        and "updated" in np.load(args.directory / "decisions.npz")["methods"]
        and args.methods
        == ["rule", "anchor_effects", "response_effects", "union_effects"]
    ):
        args.methods = ["rule", "anchor_effects", "response_effects", "updated_effects"]
    if "requested" in np.load(args.directory / "decisions.npz")["methods"]:
        args.methods = [
            "requested_refreshed",
            "realized_refreshed",
            "mixture_refreshed",
        ]
    if args.causal:
        args.methods = [
            "no_goal_refreshed",
            "no_mass_refreshed",
            "no_effect_refreshed",
            "full_refreshed",
        ]
    render(
        Path("outputs/films") / (args.name + ".mp4"),
        scenes(
            args.directory, args.actor, args.goals, args.open_loop, args.methods, panel
        ),
        5 if args.open_loop else args.step,
        True,
        panel=panel,
    )
