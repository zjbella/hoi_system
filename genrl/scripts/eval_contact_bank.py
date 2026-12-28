"""Evaluate A/A and A/B event-bank transfers in a single object frame, no controller."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from genrl.contact.bank import export_guides, load_pairs
from genrl.viz.render import _rot6d_to_matrix as rotation
from genrl.viz.render import expand_time


def render_assets(hoi):
    import mujoco as mj

    f = next((Path(__file__).resolve().parents[1] / "assets/unitree_g1").glob("*.xml"))
    mesh = hoi / "data/objects/smalltable/smalltable.obj"
    spec = (
        f.read_text()
        .replace('meshdir="./"', f'meshdir="{f.parent}/"')
        .replace(
            "<asset>",
            f'''<visual><global offwidth="640" offheight="608"/><quality offsamples="4"/><headlight ambient=".5 .5 .5" diffuse=".54 .54 .54" specular=".18 .18 .18"/></visual>
    <asset><mesh name="desk" file="{mesh}"/>
    <texture type="2d" name="floor" builtin="checker" width="512" height="512" rgb1=".22 .27 .31" rgb2=".24 .29 .34"/>
    <material name="ground" texture="floor" texrepeat="2 2" texuniform="true" reflectance="0"/>''',
        )
    )
    spec = spec.replace(
        "<worldbody>",
        """<worldbody>
    <light pos="1 -2 3" dir="-.35 .5 -1" diffuse=".7 .7 .7" directional="true"/>
    <geom type="plane" size="0 0 .1" material="ground"/>
    <geom name="table" type="mesh" mesh="desk" pos="0 0 .366" rgba=".84 .64 .43 1" contype="0" conaffinity="0"/>
    """,
    )
    m = mj.MjModel.from_xml_string(spec)
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    cam.lookat[:] = [-0.20, 0, 0.54]
    cam.azimuth = 148
    cam.elevation = -33
    cam.distance = 1.98

    return m, d, cam


def render(args, b, groups, hosts):
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco as mj

    m, d, cam = render_assets(args.hoi.resolve())
    order = [m.joint(str(n)).qposadr[0] for n in b["joint_names"]]
    out = args.out / "frames"
    if args.full:
        out = args.out / "full"
    out.mkdir(exist_ok=True)
    if args.top:
        out = args.out / "top"
        out.mkdir(exist_ok=True)
    with mj.Renderer(m, 608, 640) as ren:
        for h in hosts:
            sample = b["generated_features"][h]
            root = (sample[-1, 53:56] - sample[-1, 62:65]) @ rotation(sample[-1, 65:71])
            cam.lookat[:] = [0.46 * root[0], 0.46 * root[1], 0.61]
            cam.azimuth = 148 + np.rad2deg(np.arctan2(-root[1], -root[0]))
            cam.distance = 2.12
            cam.elevation = -28
            clips = []
            views = [
                ("source", "stance", 0, None),
                ("native", "stance", 0, "final"),
                ("cross", "stance", 1, "final"),
                ("free", "free", 1, "final"),
                ("partial", "stance", 1, "masked"),
                ("optimized", "stance", 1, "dflow"),
            ]
            if args.full:
                # No future pelvis or leg channels are pinned for these samples.
                views = [
                    views[0],
                    ("native", "free", 0, "final"),
                    ("cross", "free", 1, "final"),
                ]
                cam.distance = 2.45
                cam.elevation = -24
            if args.top:
                # Object frame and camera are identical across these three clips.
                cam.lookat[:] = [0.28 * root[0], 0.28 * root[1], 0.43]
                cam.azimuth -= 65
                cam.elevation = -75
                cam.distance = 1.95
                views = [views[0], ("donor", "stance", 1, None), views[2]]
            for name, mode, cross, method in views:
                z = groups[mode]
                i = np.flatnonzero(z["host"] == h)[cross]
                clips.append(
                    (
                        name,
                        b["generated_features"][z["donor"][i]]
                        if method is None
                        else z[method][i],
                        z["center"][i],
                        z["active"][i],
                    )
                )
            for name, clip, center, active in clips:
                frames = []
                for x in expand_time(clip[None], 10, 50)[0]:
                    r = rotation(x[65:71])
                    d.qpos[:3] = (x[53:56] - x[62:65]) @ r + [0, 0, 0.366]
                    d.qpos[3:7] = Rotation.from_matrix(
                        r.T @ rotation(x[56:62])
                    ).as_quat()[[3, 0, 1, 2]]
                    d.qpos[order] = x[:53]
                    mj.mj_forward(m, d)
                    ren.update_scene(d, camera=cam)
                    # Overlay the projected goals even on the far side of the table.
                    from PIL import Image, ImageDraw

                    im = Image.fromarray(ren.render())
                    draw = ImageDraw.Draw(im)
                    eye = ren.scene.camera[0]
                    right = np.cross(eye.forward, eye.up)
                    focal = 304 / np.tan(np.deg2rad(m.vis.global_.fovy / 2))
                    origin = (eye.pos + ren.scene.camera[1].pos) * 0.5
                    for point, use, color in zip(
                        center, active, ["#15e4bb", "#ff712f"]
                    ):
                        if not use:
                            continue
                        v = point + [0, 0, 0.366] - origin
                        scale = focal / np.dot(v, eye.forward)
                        px, py = 320 + scale * (v @ right), 304 - scale * (v @ eye.up)
                        for r, ink, width in [(12, "#113041", 5), (11, color, 3)]:
                            draw.ellipse(
                                (px - r, py - r, px + r, py + r),
                                outline=ink,
                                width=width,
                            )
                    frames.append(np.asarray(im))
                np.save(out / f"{h}_{name}.npy", np.array(frames))
            print("Rendered", h, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("hoi", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--ablate",
        action="store_true",
        help="Measure local correction without noise optimization",
    )
    view = parser.add_mutually_exclusive_group()
    view.add_argument(
        "--full",
        action="store_true",
        help="Render first-frame-only full-body predictions",
    )
    view.add_argument("--top", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--hosts", type=int, nargs="+")
    args = parser.parse_args()
    path = args.hoi / "outputs/generated_motion_novel_reconstruct.npz"
    b = dict(np.load(path))
    groups = {mode: load_pairs(args.out / mode, b) for mode in ("stance", "free")}
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    for z in groups.values():
        if str(z["bank_sha"]) != digest:
            raise ValueError("Reconstruction mismatch")
    from genrl.contact.metrics import evaluate

    report, cards = evaluate(
        b,
        groups,
        args.hoi / "data/objects/smalltable/smalltable.obj",
        ablate=args.ablate,
    )
    for name, payload in (("metrics", report), ("cases", cards)):
        (args.out / (name + ".json")).write_text(
            json.dumps(payload, indent=2, allow_nan=False)
        )
    export_guides(groups["stance"], args.out / "guides.npz")
    samples = groups["free"]["host"][::2]
    if args.render:
        render(args, b, groups, args.hosts or samples[::5])


if __name__ == "__main__":
    main()
