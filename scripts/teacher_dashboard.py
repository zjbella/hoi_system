"""Offline Teacher review for the paired 2026-12-26 recordings.

Usage from the project root: python scripts/teacher_dashboard.py
An episode is one observation even when multiple fingers are loaded.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from final_pair import compare
from review import info
from teacher_gate import checks


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def measurements(folder):
    phase, surface, grip, tasks = [
        table(folder / f"{k}.csv") for k in ("phase", "surface", "grip", "native_tasks")
    ]
    z = np.load(folder / "native.trace.npz")
    force, patch = z["force"], z["patch"]
    output = []
    for i, (a, b, g, t) in enumerate(zip(phase, surface, grip, tasks, strict=True)):
        assert a["id"] == b["id"] == g["host"] == t["host"] == str(i)
        assert int(a["end"]) == z["length"][i] and int(a["event"]) == z["clock"][i]
        assert not any(int(a[k]) for k in ("phase_bad", "id_bad", "labels_bad"))
        start = max(1, int(a["event"]) - 10)
        stop = min(int(a["event"]) + 60, int(a["end"]))
        hand = int(a["cue"])
        sel = slice(0, 6) if hand == 1 else slice(6, 12) if hand == 2 else slice(None)
        active = force[start - 1 : stop, i, sel] > 1.0
        pts = patch[start - 1 : stop, i, sel]
        # Mesh data/objects/smalltable/smalltable.obj, in object coordinates.
        # Require the point to be 1 cm inside all edges and within 4 mm of the top plane.
        x, y, h = np.moveaxis(pts, -1, 0)
        inset = (
            (x > -0.16767221)
            & (x < 0.16929561)
            & (y > -0.17499345)
            & (y < 0.17298730)
            & (np.abs(h - 0.00125546) < 0.004)
        )
        top_only = active.any(1) & (~active | inset).all(1)

        def streak(m):
            return bool(
                len(m) >= 3
                and (np.convolve(m.astype(int), [1, 1, 1], "valid") >= 3).any()
            )

        row = {
            k: int(a[k])
            for k in (
                "id",
                "cue",
                "event",
                "onset",
                "horizon",
                "first_load",
                "load_type",
                "end",
                "timeout",
                "pose",
                "end_pose",
                "last_10_pose",
                "load_both",
                "both_pre_cue",
                "both_post_cue",
                "both_full",
            )
        }
        row.update(
            {
                k: round(float(a[k]), 5)
                for k in ("max_move_m", "closest_m", "end_m", "end_rad")
            }
        )
        row.update(
            {
                k: int(b[k])
                for k in (
                    "loaded",
                    "qualified",
                    "opposed",
                    "opposed_then_move",
                    "ref_opposition",
                )
            }
        )
        row.update({k: int(g[k]) for k in ("actor_together", "demo_together")})
        row.update(
            {k: a[k] for k in ("split", "motion", "labels", "L_patch_m", "R_patch_m")}
        )
        row.update(
            kind=t["kind"],
            raised=t["raised"] == "True",
            supported=t["supported"] == "True",
            peak=float(t["peak_clearance"]),
            target=float(t["target_clearance"]),
            inset=streak(top_only),
            only_top=bool(streak(top_only) and inset[active].all()),
            link=float(g["contact_link_cm"]) if g["contact_link_cm"] else None,
        )
        assert a["motion"].endswith(f"_v0{i % 5}")
        output.append(row)
    assert len(output) == 210
    return output


def curves(folder):
    raw = table(folder / "teacher/curve.csv")
    keys = (
        "train/stats/termination/max_episode_length",
        "train/stats/success",
        "actor/symmetry_loss",
    )
    result = []
    for stop in range(100, 2001, 100):
        batch = [r for r in raw if stop - 100 <= int(r["_step"]) < stop]
        result.append(
            [stop]
            + [
                round(
                    mean(
                        float(r[k])
                        for r in batch
                        if r[k] and math.isfinite(float(r[k]))
                    ),
                    6,
                )
                for k in keys
            ]
        )
    return result


def main(base, films):
    data = {}
    for ident, left, right in (
        ("equal", "control2000", "main2000"),
        ("current", "control2300", "main2050"),
    ):
        compare(base / left, base / right, base / ident, final=False)
        data[ident] = [measurements(base / k) for k in (left, right)]
        for k, rr in zip((left, right), data[ident]):
            print(
                k,
                checks(base / k)["pose"],
                "single hand: top streak, top only, thumb and other",
                [
                    sum(bool(pred(r)) for r in rr if r["cue"] != 3)
                    for pred in (
                        lambda r: r["inset"],
                        lambda r: r["only_top"],
                        lambda r: r["actor_together"] >= 3,
                    )
                ],
            )
    compare(base / "main2000", base / "main2050", base / "main_progress", final=False)
    compare(
        base / "control2000",
        base / "control2300",
        base / "control_progress",
        final=False,
    )
    data["films"] = {}
    for film in (
        [f"paired2000_v0{v}" for v in range(5)]
        + ["paired_current"]
        + [f"paired_current_v0{v}" for v in range(1, 5)]
    ):
        f = info(films / (film + ".mp4"), verify=True)
        chapters = f["chapters"]
        assert len(chapters) == 42 and f["fps"] == 10
        latest = film.startswith("paired_current")
        a, b = data["current" if latest else "equal"]
        for idx, c in enumerate(chapters):
            j = c["host"]
            assert j == 5 * idx + (0 if film == "paired_current" else int(film[-1]))
            assert c["name"] == a[j]["motion"] == b[j]["motion"]
            assert c["lengths"] == [a[j]["horizon"], a[j]["end"], b[j]["end"]]
            assert abs(c["event"] * 50 - a[j]["event"]) < 0.001
        data["films"][film] = chapters
    runs = base.parent if base.name == "eval" else base
    data["curves"] = [curves(runs / ("ref_" + k)) for k in ("control", "main")]
    data["mirror"] = []
    for k in ("control", "main"):
        probe = json.loads((base / f"probe_{k}/mirror.json").read_text())[-1]
        report = json.loads((base / f"sides_{k}/report.json").read_text())
        assert probe["step"] == 20 and probe["exact_repeat"] == 0
        z = np.load(base / f"sides_{k}/first.npz")
        orig, reflected = np.split(z["goal"], 2)
        assert np.array_equal(z["host"], np.arange(420))
        raw = np.load(base / f"{k}2000/first.npz")["goal"]
        repeat = int((orig != raw).sum())
        flip = int((orig != reflected).sum())
        data["mirror"].append([probe["relative_gap"], report, repeat, flip])
    text = Path(__file__).with_name("teacher_dashboard.html").read_text()
    out = films / "teacher_1226.html"
    out.write_text(
        text.replace(
            "__DATA__",
            json.dumps(
                data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).replace("<", r"\u003c"),
        )
    )
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("evidence/dec26"))
    p.add_argument("--films", type=Path, default=Path("films"))
    args = p.parse_args()
    main(args.base, args.films)
