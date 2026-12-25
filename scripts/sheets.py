"""Reproducible contact sheets from chapters, labelled by absolute video time."""

import argparse
import io
import json
import subprocess
from fractions import Fraction
from pathlib import Path

from PIL import Image, ImageDraw


def sample(movie, t, width=856, crop=None):
    pre = ("crop=" + crop + ",") if crop else ""
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-ss",
        str(t),
        "-i",
        str(movie),
        "-frames:v",
        "1",
        "-vf",
        pre + f"scale={width}:-2",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    return Image.open(io.BytesIO(subprocess.check_output(cmd))).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", type=Path)
    ap.add_argument("indices", type=int, nargs="*", help="1-based chapter numbers")
    ap.add_argument("--times", nargs="+", default=["0.1", "0.6", "end"])
    ap.add_argument("--width", type=int, default=750)
    ap.add_argument("--crop", type=str)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    m = a.name.with_suffix(".mp4")
    meta = json.loads(m.with_suffix(".json").read_text())
    fps = float(
        Fraction(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=avg_frame_rate",
                    "-of",
                    "default=nokey=1:noprint_wrappers=1",
                    str(m),
                ],
                text=True,
            ).strip()
        )
    )
    shots = []
    for i in a.indices or range(1, len(meta) + 1):
        row = meta[i - 1]
        for s in a.times:
            first = round(row["start"] * fps)
            last = first + round(row["seconds"] * fps) - 1
            target = (
                first + round((row["event"] + float(s)) * fps) if s != "end" else last
            )
            t = min(last, max(first, target)) / fps
            # ffmpeg seeks to first frame >= t. Avoid a rounding-up to next chapter.
            shot = sample(m, max(0, t - 0.001), a.width, a.crop)
            d = ImageDraw.Draw(shot)
            d.rectangle((0, 0, 114, 13), fill="black")
            d.text((2, 1), f"#{i}  h{row['host']}  {t:.2f}s", fill="white")
            shots.append(shot)
    w, h = shots[0].size
    result = Image.new("RGB", (w, h * len(shots)))
    for j, x in enumerate(shots):
        result.paste(x, (0, j * h))
    result.save(a.out or m.with_suffix(".jpg"), quality=93)


if __name__ == "__main__":
    main()
