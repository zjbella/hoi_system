"""Source and rollout are different references. Label each lane with its own goal."""

from pathlib import Path
import argparse
import numpy as np
from film import pairs, real, joint_names, reference, render
from grasp_audit import NAMES
import renderer as rt


def run(part, archive=None):
    work = Path("outputs/dec26/work")
    z = np.load(work / "d4_rollout.json.trace.npz")
    take = {n: i for i, n in enumerate(z["source_id"])}
    clip = np.load("../weave24/newrl/data/weave/smalltable_rollout.npz")
    joints = [list(z["names"]).index(k) for k in joint_names]
    y = z["state"].copy()
    y[:, :, 7:60] = y[:, :, np.array(joints) + 7]
    r = np.column_stack(
        (
            clip["body_pos_w"][:, 0],
            clip["body_quat_w"][:, 0],
            clip["joint_pos"][:, joints],
            clip["object_pos_w"],
            clip["object_quat_w"],
        )
    )
    starts = np.cumsum(clip["motion_lengths"]) - clip["motion_lengths"]
    first, second = {
        None: ("stopped_control", "stopped_main"),
        "source": ("raw26", "roll26_on_source"),
        "rollout": ("raw26_on_rollout", "roll26"),
    }[archive]
    c, zc = real(Path("outputs/eval") / first / "native.trace.npz")
    m, zm = real(Path("outputs/eval") / second / "native.trace.npz")
    if archive:
        expected = np.array(z["source_id"]) if archive == "rollout" else np.arange(210)
        for tag in (first, second):
            schedule = np.load(Path("outputs/eval") / tag / "alignment_runtime.npz")
            np.testing.assert_array_equal(schedule["source_ids"], expected)
        np.testing.assert_allclose(zc["goal"], zm["goal"], atol=1e-5)
        np.testing.assert_allclose(zc["state"][0], zm["state"][0], atol=1e-4)

    ids = [i for i in range(210) if pairs["active"][i].sum() == 1 and i % 5 == part]
    assert len(ids) == 15
    forces = [
        None,
        zc["force"],
        zm["force"],
        None,
        z["force"][:, :, [list(z["tips"]).index(k) for k in NAMES]],
    ]
    titles = [
        "Original reference",
        "PPO / stopped",
        "Finger / stopped",
        "Rollout reference",
        "SuperMimic / d4d14199",
    ]

    if archive:
        titles = [
            "Reference / " + archive,
            "PPO trained on original",
            "PPO trained on rollout",
        ]
        forces = forces[:3]

    def scenes():
        for i in ids:
            a = take[i]
            g = z["goal"][a]
            e = int(z["target_frame"][a])
            s = starts[a]
            if archive:
                k = a if archive == "rollout" else i
                demo = r[s : s + e + 1] if archive == "rollout" else reference(i, e + 1)
                np.testing.assert_allclose(c[k][1][:3], demo[-1, 60:63], atol=0.0001)
                hand = "R" if pairs["active"][i, 1] else "L"
                yield (
                    i,
                    titles,
                    [(demo, c[k][1]), c[k], m[k]],
                    int(pairs["event"][i]),
                    hand + " / identical " + archive + " target",
                )
                continue
            np.testing.assert_allclose(c[i][1][:3], z["common"][a, :3], atol=0.0001)
            np.testing.assert_allclose(y[0, a, :3], r[s, :3], atol=0.0001)
            hand = "R" if pairs["active"][i, 1] else "L"
            yield (
                i,
                titles,
                [
                    (reference(i, e + 1), c[i][1]),
                    c[i],
                    m[i],
                    (r[s : s + e + 1], g),
                    (y[: int(z["steps"][a]) + 1, a], g),
                ],
                int(pairs["event"][i]),
                hand + " / each reference has its own goal",
            )

    def panel(draw, x, y, i, j, t):
        h = ids[i]
        hand = int(pairs["active"][h, 1])
        if forces[j] is None:
            draw.text(
                (x + 12, y + 16),
                "REFERENCE   /   no force readout",
                fill="#839bb0",
                font=rt.mono,
            )
            return
        k = take[h] if j == 4 or archive == "rollout" else h
        a = (
            forces[j][max(t - 1, 0), k].reshape(2, 6)[hand] > 1
            if t
            else np.zeros(6, bool)
        )
        draw.text((x + 12, y + 17), "LR"[hand] + "  >1N", font=rt.mono, fill="white")
        for u, n in enumerate(("T1", "T2", "I", "M", "R", "P")):
            xx = x + 113 + u * 60
            draw.rounded_rectangle(
                (xx - 23, y + 9, xx + 23, y + 43),
                5,
                fill="#7ff6c5" if a[u] else "#233247",
            )
            draw.text(
                (xx, y + 26),
                n,
                anchor="mm",
                font=rt.mono,
                fill="#10202b" if a[u] else "#8a9bb4",
            )

    panel.height = 48
    prefix = f"final26_{archive}" if archive else "onehand26"
    render(
        Path("outputs/films") / f"{prefix}_v0{part}.mp4",
        scenes(),
        step=5,
        show_goal=True,
        panel=panel,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int, choices=range(5))
    p.add_argument("--archive", choices=["source", "rollout"])
    a = p.parse_args()
    run(a.part, a.archive)
