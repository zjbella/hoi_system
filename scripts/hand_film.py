"""Hand articulation diagnostic. The two mixed columns are kinematic only.

Each camera stays in the instantaneous table frame. Root/wrist/arm transforms
are untouched in each source frame. Swap the 24 reference/observed digit joints
only and check that all six landmarks move as expected from forward kinematics.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import renderer as rt
from film import bold, cam, joint_names, m, model, mono, names, pairs, reference
from grasp_audit import NAMES
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation


def canonical(state):
    v = state.copy()
    q = Rotation.from_quat(state[:, [64, 65, 66, 63]]).inv()
    v[:, :3] = q.apply(v[:, :3] - v[:, 60:63])
    v[:, 2] += 1.2
    v[:, 3:7] = (q * Rotation.from_quat(v[:, [4, 5, 6, 3]])).as_quat()[:, [3, 0, 1, 2]]
    v[:, 60:67] = [0, 0, 1.2, 1, 0, 0, 0]
    return v


def film(file, output, stride=2):
    z = np.load(file)
    assert joint_names == z["names"].tolist()
    state = z["state"]
    times = z["clock"]
    hands = pairs["active"]
    ids = np.flatnonzero((z["host"] % 5 == 0) & (hands[z["host"]].sum(-1) == 1))
    digits = np.array(
        [7 + i for i, k in enumerate(joint_names) if k.startswith(("R_", "L_"))]
    )
    assert len(digits) == 24
    labels = [
        "Demonstration",
        "Recorded Teacher",
        "Teacher + demo digits",
        "Demo + teacher digits",
    ]
    colors = ["#e4eaf0", "#91EADA", "#fac67a", "#fac67a"]
    w, h = 416, 316
    fps = 50 // stride
    stream = rt.pipe(output, 4 * w, 2 * h + 144, fps)
    records = []
    force = z["force"]
    opt = m.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[0] = 1

    total = 0
    try:
        with m.Renderer(model, h, w) as renderer:
            rt.ren = renderer
            for seq, i in enumerate(ids):
                host = z["host"][i]
                clock = times[i]
                first = 0
                # Show the entire measured episode, never the following reset.
                last = int(z["length"][i])
                observed = canonical(state[: last + 1, i, :67])
                demo = canonical(reference(host, last + 1))
                if len(demo) < len(observed):
                    demo = demo[np.arange(last + 1).clip(max=len(demo) - 1)]
                assert np.isfinite(observed).all()
                o, d = observed.copy(), demo.copy()
                o[:, digits] = demo[:, digits]
                d[:, digits] = observed[:, digits]
                hand = int(np.argmax(hands[host]))
                mark = pairs["center"][0, host, hand].copy()
                theta = np.degrees(np.arctan2(mark[1], mark[0]))
                mark[2] += 1.20
                start = total
                key = "R" if hand else "L"
                finger_ids = [model.body(f).id for f in NAMES[hand * 6 : hand * 6 + 6]]
                # Hide unrelated links to expose the loaded side at both views.
                prefix = "right_wrist_" if hand else "left_wrist_"
                for g, body in enumerate(model.geom_bodyid):
                    name = model.body(int(body)).name
                    model.geom_group[g] = (
                        0
                        if (name == "desk" or name.startswith((key + "_", prefix)))
                        else 4
                    )
                for t in range(0, last + stride, stride):
                    t = min(last, t)
                    frame = Image.new("RGB", (w * 4, 2 * h + 144), "#0B1321")
                    draw = ImageDraw.Draw(frame)
                    draw.text(
                        (16, 12),
                        f"{seq + 1:02d}/{len(ids)}   {names[host]}   {key}     table frame",
                        font=bold,
                        fill="#d5dfeb",
                    )
                    draw.text(
                        (4 * w - 16, 12),
                        f"{t / 50:4.2f}s    cue {clock / 50:4.2f}s    |    mixed poses are NOT physical rollouts",
                        anchor="ra",
                        font=bold,
                        fill="#fac67a",
                    )
                    for j, x in enumerate((demo, observed, o, d)):
                        draw.text(
                            (w * (j + 0.5), 51),
                            labels[j],
                            font=bold,
                            fill=colors[j],
                            anchor="ma",
                        )
                        cam.lookat[:] = mark
                        # Camera faces the table, slightly off-axis to expose thumb and fingers.
                        for view, angle, elevation, distance in [
                            (0, 25, -25, 0.78),
                            (1, -52, 8, 0.52),
                        ]:
                            cam.azimuth = theta + 180 + angle
                            cam.elevation = elevation
                            cam.distance = distance
                            v = x[t]
                            if not view:
                                rt.d.qpos[:7] = v[:7]
                                rt.d.qpos[rt.order] = v[7:60]
                                rt.d.mocap_pos[0] = v[60:63]
                                rt.d.mocap_quat[0] = v[63:67]
                                m.mj_forward(model, rt.d)
                            renderer.update_scene(rt.d, camera=cam, scene_option=opt)
                            a = Image.fromarray(renderer.render().copy())
                            frame.paste(a, (w * j, 84 + view * (h + 2)))
                        links = rt.d.xpos[finger_ids]
                        if j == 0:
                            ground = links.copy()
                        e = 100 * np.linalg.norm(links - ground, axis=-1).mean()
                        txt = f"Link error  {e:4.1f} cm"
                        if j == 1 and t:
                            f = force[t - 1, i].reshape(2, 6)[hand]
                            txt += f"    max  {f.max():.0f} N"
                        draw.text(
                            (w * (j + 0.5), 2 * h + 104),
                            txt,
                            font=mono,
                            fill=colors[j],
                            anchor="ma",
                        )
                    stream.stdin.write(frame.tobytes())
                    total += 1
                records.append(
                    {
                        "host": int(host),
                        "name": str(names[host]),
                        "note": "Fixed table view / mixed poses",
                        "titles": labels,
                        "start": start / fps,
                        "seconds": (total - start) / fps,
                        "event": float((clock - first) / 50),
                        "lengths": [last] * 4,
                    }
                )
                print(int(host), "frames", total, flush=True)
    finally:
        stream.stdin.close()
        assert stream.wait() == 0
    output.with_suffix(".json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("trace", type=Path)
    a.add_argument("--step", type=int, choices=(1, 2, 5), default=2)
    args = a.parse_args()
    film(args.trace, Path("outputs/films") / (args.name + ".mp4"), args.step)
