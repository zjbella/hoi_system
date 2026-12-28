"""Re-render the measured simulation trajectory using G1's MJCF, without re-simulating the policy."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import renderer as rt
import yaml
from PIL import Image, ImageDraw
from renderer import H, W, bold, cam, m, model, mono

root = Path("outputs/history/bank")
workspace = Path(os.environ.get("HOI_ROLLOUT_DIR", "outputs"))
archive = Path(os.environ["HOI_ARCHIVE"]) if os.environ.get("HOI_ROLLOUT_DIR") else Path("data/smalltable_42clip_var5.npz")
joint_names = yaml.safe_load((archive.parent/"meta.yaml").read_text())["joint_names"]
rt.order = [model.joint(k).qposadr[0] for k in joint_names]
pairs = np.load(workspace/"reference_pairs.npz")
raw = np.load(archive)
names = raw["motion_names"]
offsets = np.cumsum(raw["motion_lengths"]) - raw["motion_lengths"]
ref = np.concatenate(
    [
        raw["body_pos_w"][:, 0],
        raw["body_quat_w"][:, 0],
        raw["joint_pos"],
        raw["object_pos_w"],
        raw["object_quat_w"],
    ],
    -1,
)
colors = ["#f1f2f3", "#70e1c1", "#95c7ff", "#ffbe74", "#d59df2"]


def reference(i, length):
    off = offsets[i]
    return ref[off : off + min(length, raw["motion_lengths"][i])]


def archive(folder):
    t = np.load(folder / "traces.npz")
    assert joint_names == t["names"].tolist()
    data = t["state"][..., :67].copy()
    rows = json.loads((folder / "episodes.json").read_text())
    target = t["target"]

    def get(i, j=0):
        idx = 3 * i + j
        item = rows[idx]
        assert item["host"] == i
        return data[: item["steps"] + 1, idx], target[idx], item["target_frame"]

    return get


def real(file):
    z = np.load(file)
    assert list(z["names"]) == joint_names
    x = z["state"]
    length = z["length"]
    assert np.all(length < len(x))
    return [(x[: n + 1, i], g) for i, (n, g) in enumerate(zip(length, z["goal"]))], z


def legacy(mode):
    grip = archive(Path("outputs/previous/grip_eval"))
    if mode == "old_single":
        ls = [
            archive(root / "teacher23" / (k + "_median")) for k in ("legacy", "arm")
        ] + [grip]
        idx = np.where((pairs["active"].sum(1) == 1) & (np.arange(210) % 5 == 0))[0]
        titles = [
            "Reference",
            "Teacher / November",
            "Teacher / Arm",
            "Teacher / Grip 1300",
        ]
    else:
        student = archive(root / "fidelity/Surface27/paired")
        idx = np.where(
            pairs["held"]
            & pairs["active"].all(1)
            & pairs["active"][pairs["donors"][:, 0]].all(1)
        )[0]
        titles = [
            "Reference A",
            "Teacher / Grip 1300",
            "Surface27 / native A",
            "Surface27 / donor B",
        ]
    for i in idx:
        lanes = (
            [f(i) for f in ls]
            if mode == "old_single"
            else [grip(i), student(i), student(i, 2)]
        )
        goal = lanes[0][1]
        for x, g, t in lanes:
            np.testing.assert_allclose(g, goal, atol=0.0001)
            np.testing.assert_allclose(x[0], lanes[0][0][0], atol=0.0001)
            assert t == lanes[0][2]
        cut = lanes[0][2]
        motions = [(reference(i, cut + 1), goal)] + [(x, g) for x, g, _ in lanes]
        yield (
            int(i),
            titles,
            motions,
            int(pairs["event"][i]),
            "single hand"
            if mode == "old_single"
            else "A / B  " + str(pairs["donors"][i, 0]),
        )


def shot(state, az, side, g=None):
    cam.azimuth = az
    cam.elevation = -17
    rt.follow(state)
    main = Image.fromarray(rt.render(state, g).copy())
    cam.distance = 1.05
    cam.lookat[:] = state[60:63]
    if g is None:
        cam.azimuth = az + side
    else:
        # Table-to-robot line changes during transport; keep the hands visible
        # from the object side rather than looking through the robot's back.
        base = np.degrees(np.arctan2(*(state[:2] - state[60:62])[::-1]))
        cam.azimuth = base + 24
    cam.elevation = -10
    detail = Image.fromarray(rt.render(state).copy()).crop((0, 74, W, 322))
    return main, detail


def clearance(v):
    R = np.empty(9, dtype=float)
    m.mju_quat2Mat(R, v[63:67].astype(float))
    return (vertices @ R.reshape(3, 3)[2]).min() + v[62]


vertices = np.asarray(
    [
        [float(x) for x in r.split()[1:4]]
        for r in rt.table.read_text().splitlines()
        if r.startswith("v ")
    ]
)


def render(path, cases, step=2, show_goal=False, panel=None, scene_name=None):
    scenes = list(cases)
    bar = 94
    height = bar + H + 252 + 62 + (panel.height if panel else 0)
    fps = 50 // step
    frames = 0
    table = []
    n = len(scenes[0][1])
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = rt.pipe(path, n * W, height, fps)
    try:
        with m.Renderer(model, H, W) as ren:
            rt.ren = ren
            for k, (i, titles, lanes, clock, note) in enumerate(scenes):
                assert len(lanes) == len(titles) == n
                name = str(names[i]) if scene_name is None else scene_name(i)
                end = max(len(x) - 1 for x, g in lanes)
                v = lanes[0][0][0]
                az = float(np.degrees(np.arctan2(*(v[60:62] - v[:2])[::-1])) + 119)
                cache = [None] * n
                first = frames
                for t in range(0, end + step, step):
                    t = min(t, end)
                    image = Image.new("RGB", (n * W, height), "#0B1321")
                    draw = ImageDraw.Draw(image)
                    draw.text(
                        (18, 11),
                        f"G1    /    {k + 1:02d} of {len(scenes):02d}",
                        font=bold,
                        fill="#EEF8FF",
                    )
                    draw.text(
                        (n * W // 2, 11),
                        f"{name.replace('sub17_smalltable_', '')}    /    {note}",
                        anchor="ma",
                        font=bold,
                        fill="#E0EBFA",
                    )
                    draw.text(
                        (n * W - 18, 11),
                        f"t {t / 50:4.2f} s    |    cue {clock / 50:.2f} s",
                        anchor="ra",
                        font=mono,
                        fill="#CCD8EB",
                    )
                    draw.rectangle((0, 43, n * W, 46), fill="#223853")
                    draw.rectangle((0, 43, round(n * W * t / end), 46), fill="#63DBC4")
                    tick = round(n * W * clock / end)
                    if 0 <= tick < n * W:
                        draw.rectangle((tick - 2, 40, tick + 2, 49), fill="#FFC673")
                    for j, (x, g) in enumerate(lanes):
                        last = len(x) - 1
                        pos = min(last, t)
                        v = x[pos]
                        shift = j * W
                        if not cache[j] or cache[j][0] != pos:
                            side = (
                                -55
                                if scene_name is not None or pairs["active"][i].all()
                                else (-65 if pairs["active"][i, 1] else -164)
                            )
                            cache[j] = (
                                pos,
                                *shot(v, az, side, g if show_goal else None),
                            )
                        _, main, detail = cache[j]
                        image.paste(main, (shift, bar))
                        image.paste(detail, (shift, bar + H + 4))
                        draw.text(
                            (shift + 15, 58), titles[j], font=bold, fill=colors[j]
                        )
                        draw.rectangle(
                            (shift, bar - 3, shift + W, bar - 1), fill=colors[j]
                        )
                        draw.line(
                            (shift, bar, shift, height - 1), fill="#101B2E", width=3
                        )
                        if t >= last:
                            draw.rounded_rectangle(
                                (shift + 12, bar + 10, shift + 90, bar + 41),
                                radius=6,
                                fill="#522F38",
                            )
                            draw.text(
                                (shift + 22, bar + 15), "END", font=bold, fill="#FFE8D4"
                            )
                        if panel:
                            panel(draw, shift, height - panel.height - 56, k, j, pos)
                        dist = np.linalg.norm(v[60:63] - g[:3])
                        angle = 2 * np.arccos(np.clip(abs(v[63:67] @ g[3:]), 0, 1))
                        lift = (
                            clearance(v) - clearance(x[0])
                            if show_goal
                            else v[62] - x[0, 62]
                        )
                        label = "dMinZ" if show_goal else "dz"
                        draw.text(
                            (shift + 14, height - 41),
                            f"Err {dist * 100:5.1f} cm   {np.degrees(angle):5.1f} deg  {label} {lift * 100:+5.1f} cm",
                            font=mono,
                            fill="#88EEC4"
                            if (dist <= 0.15 and angle <= 0.4)
                            else "#DCE5EE",
                        )
                    stream.stdin.write(image.tobytes())
                    frames += 1
                table.append(
                    {
                        "host": int(i),
                        "name": name,
                        "note": note,
                        "titles": titles,
                        "start": first / fps,
                        "seconds": (frames - first) / fps,
                        "event": float(clock / 50),
                        "lengths": [len(x) - 1 for x, _ in lanes],
                    }
                )
                print("episode", k + 1, "of", len(scenes), i, frames, flush=True)
    finally:
        stream.stdin.close()
        status = stream.wait()
    assert status == 0
    path.with_suffix(".json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["old_single", "old_dual"])
    args = a.parse_args()
    render(Path("outputs/films") / (args.mode + ".mp4"), legacy(args.mode))
