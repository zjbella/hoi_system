"""Deterministic video and contact metrics for native/cross two-hand Student3 pairs."""

import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio_ffmpeg
import mujoco as m
import numpy as np
from PIL import ImageFont

W, H = 480, 396
path = next((Path(__file__).resolve().parents[1] / "genrl/assets/unitree_g1").resolve().glob("*.xml"))
table = Path("data/objects/smalltable/smalltable.obj").resolve()
xml = (
    path.read_text()
    .replace('meshdir="./"', f'meshdir="{path.parent}/"')
    .replace(
        "<asset>",
        f"""
<visual><global offwidth="640" offheight="480"/><quality offsamples="1" shadowsize="1024"/>
<headlight diffuse=".58 .58 .58" ambient=".39 .39 .39" specular=".16 .16 .16"/></visual>
<asset><mesh name="desk" file="{table}"/>
<texture name="floor" type="2d" builtin="checker" rgb1=".31 .36 .43" rgb2=".34 .39 .46" width="512" height="512"/>
<material name="ground" texture="floor" texrepeat="2 2" texuniform="true" reflectance=".04"/>""",
    )
    .replace(
        "<worldbody>",
        """
<worldbody><light pos="2 -2 5" dir="-.35 .12 -1" directional="true" diffuse=".57 .55 .50" castshadow="true"/>
<geom type="plane" size="0 0 .1" material="ground"/><body mocap="true" name="desk"><geom type="mesh" mesh="desk" rgba=".91 .53 .21 1"/></body>""",
    )
)
model = m.MjModel.from_xml_string(xml)
d = m.MjData(model)
cam = m.MjvCamera()
fonts = "/usr/share/fonts/truetype/liberation/Liberation"
bold = ImageFont.truetype(fonts + "Sans-Bold.ttf", 20)
regular = ImageFont.truetype(fonts + "Sans-Regular.ttf", 17)
mono = ImageFont.truetype(fonts + "Mono-Regular.ttf", 17)

ff = imageio_ffmpeg.get_ffmpeg_exe()


def follow(v):
    cam.lookat[:2] = (v[:2] + v[60:62]) * 0.5
    cam.lookat[2] = max(0.74, (v[62] + 0.26) * 0.485)
    cam.distance = max(
        2.85,
        2.46 + 0.64 * np.linalg.norm(v[:2] - v[60:62]),
        2.9 + max(0.0, v[62] - 1.48) * 1.55,
    )


order = None
ren = None


def target_outline(geom, g):
    # Outline of goal tabletop and legs. Uses simulator wxyz pose, not the reference.
    R = np.empty(9, dtype=float)
    m.mju_quat2Mat(R, g[3:].astype(float))
    pts = np.array(
        [[-0.177, -0.184, 0], [0.179, -0.184, 0], [0.179, 0.183, 0], [-0.177, 0.183, 0]]
    )
    xyz = np.concatenate([pts, pts - [0, 0, 0.351]], 0) @ R.reshape(3, 3).T + g[:3]
    for j in range(4):
        for k in ((j + 1) % 4, j + 4):
            seg = geom.geoms[geom.ngeom]
            rgba = (
                [0.22, 0.91, 0.97, 0.66]
                if (j, k) != (0, 1)
                else [0.94, 0.76, 0.12, 0.9]
            )
            m.mjv_initGeom(
                seg,
                m.mjtGeom.mjGEOM_CAPSULE,
                np.zeros(3),
                np.zeros(3),
                np.eye(3).flatten(),
                np.array(rgba, dtype=np.float32),
            )
            m.mjv_connector(seg, m.mjtGeom.mjGEOM_CAPSULE, 0.0035, xyz[j], xyz[k])
            geom.ngeom += 1


def render(v, g=None):
    d.qpos[:7] = v[:7]
    d.qpos[order] = v[7:60]
    d.mocap_pos[0] = v[60:63]
    d.mocap_quat[0] = v[63:67]
    m.mj_forward(model, d)
    ren.update_scene(d, camera=cam)
    if g is not None:
        target_outline(ren.scene, g)
    return ren.render()


def pipe(name, w, h, fps):
    return subprocess.Popen(
        [
            ff,
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-vcodec",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-crf",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(name),
        ],
        stdin=subprocess.PIPE,
    )
