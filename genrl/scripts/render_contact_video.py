"""Compose the kinematic evaluation into three group-meeting comparisons."""

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLUMNS = {
    "donor": ("B  原生重建", "stance/cross/donor"),
    "source": ("A  原生重建", "stance/own/source"),
    "native": ("A  同源请求", "stance/own/final"),
    "cross": ("B  跨示范请求", "stance/cross/final"),
    "free": ("B  仅固定起点", "free/cross/final"),
    "partial": ("01  部分条件生成", "stance/cross/masked"),
    "optimized": ("02  加入 D-Flow", "stance/cross/dflow"),
    "refined": ("03  加入上身修正", "stance/cross/final"),
    "pinned": ("B  保留 A 的站位", "stance/cross/final"),
}
MOVIES = {
    "generator_comparison_v2": (
        "同一起点，切换接触请求",
        ("source", "native", "cross"),
    ),
    "stance_comparison": (
        "跨示范时，站位如何影响接近动作？",
        ("source", "free", "pinned"),
    ),
    "generation_steps": (
        "固定 A 的站位，逐步改善 B 的接触位置",
        ("partial", "optimized", "refined"),
    ),
}
BG, INK, SUB = "#0b1726", "#f2f6fa", "#b1c4d7"
ACCENTS = ["#a2c6ee", "#64decd", "#f7bd76"]


@lru_cache(None)
def font(directory, size, bold):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(
        str(directory / f"NotoSansCJK-{weight}.ttc"), size, index=2
    )


def slide(args, title, columns, data, h, index):
    bg = Image.new("RGB", (1920, 900), BG)
    pen = ImageDraw.Draw(bg)

    def put(x, y, text, size, color=INK, bold=False):
        f = font(args.fonts, size, bold)
        pen.text((x, y), text, fill=color, font=f, anchor="lm")

    put(34, 48, title, 39, bold=True)
    k = data["stance/cross/final"]["donor"]
    put(1254, 48, f"A {h:03}   /   B {k:03}", 30, INK, True)
    put(1715, 48, f"{index:02}   /   {len(args.hosts):02}", 27, SUB, True)
    for j, name in enumerate(columns):
        x = j * 640
        label, key = COLUMNS[name]
        case = data[key]
        pen.rectangle((x, 96, x + 639, 163), fill="#182b40")
        pen.rectangle((x, 96, x + 638, 99), fill=ACCENTS[j])
        put(x + 32, 129, label, 29, ACCENTS[j], True)
        side = {(True, True): "双手", (True, False): "左手", (False, True): "右手"}[
            tuple(case["active"])
        ]
        put(x + 517, 129, side, 25)
        put(x + 32, 808, f"末帧误差  {case['gap_cm']:.1f} cm", 26, INK, True)
        reason = "几何通过"
        if case["gap_cm"] > 8:
            reason = "未到位"
        elif case["depth_mm"] > 3:
            reason = f"穿入 {case['depth_mm']:.1f} mm"
        elif not case["clear"]:
            reason = "另一手过近"
        put(x + 370, 808, reason, 24, "#73dcc4" if case["passed"] else "#ffaf93")
    for i, (name, color) in enumerate(
        [("左手目标", "#15e4bb"), ("右手目标", "#ff712f")]
    ):
        x = 36 + i * 180
        pen.ellipse((x, 856, x + 20, 876), outline=color, width=4)
        put(x + 34, 865, name, 21, SUB)
    put(474, 865, "误差取指定手中较大值   /   几何检查不代表抓取成功", 21, SUB)
    put(1360, 865, "MuJoCo 运动学回放   ·   0.4× 慢放", 22, SUB)
    return np.asarray(bg)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fonts", type=Path, default=Path("/usr/share/fonts/opentype/noto"))
    view = p.add_mutually_exclusive_group()
    view.add_argument(
        "--full",
        action="store_true",
        help="Render first-frame-only full-body predictions",
    )
    view.add_argument("--top", action="store_true")
    p.add_argument("--hosts", type=int, nargs="+")
    args = p.parse_args()
    cases = json.loads((args.out / "cases.json").read_text())
    args.hosts = args.hosts or list(map(int, cases))[::5]
    movies = (
        {"alignment_top": ("同一张桌子，两种站位", ("source", "donor", "pinned"))}
        if args.top
        else MOVIES
    )
    if args.full:
        COLUMNS.update(
            native=("A  同源全身生成", "free/own/final"),
            cross=("B  跨示范全身生成", "free/cross/final"),
        )
        movies = {
            "contact_comparison_full": (
                "只给机器人首帧，生成完整接近动作",
                ("source", "native", "cross"),
            )
        }
    for movie, (title, columns) in movies.items():
        target = args.out / (movie + ".mp4")
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1920x900",
            "-r",
            "20",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "6",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(target),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for index, h in enumerate(args.hosts, 1):
                base = slide(args, title, columns, cases[str(h)], h, index)
                names = ["cross" if c in {"refined", "pinned"} else c for c in columns]
                samples = [
                    np.load(
                        args.out
                        / ("full" if args.full else ("top" if args.top else "frames"))
                        / f"{h}_{c}.npy",
                        mmap_mode="r",
                    )
                    for c in names
                ]
                frame = base.copy()
                for i in range(46):
                    for j, clip in enumerate(samples):
                        frame[164:772, j * 640 : (j + 1) * 640] = clip[i]
                    frame[164:772, 639:642] = frame[164:772, 1279:1282] = [11, 23, 38]
                    frame[769:773, : round(1920 * (i + 1) / 46)] = [111, 230, 208]
                    proc.stdin.write(frame)
                for _ in range(18):
                    proc.stdin.write(frame)
                if index == 1:
                    Image.fromarray(frame).save(target.with_suffix(".png"))
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError(f"ffmpeg failed for {movie}")
        print(target, flush=True)


if __name__ == "__main__":
    main()
