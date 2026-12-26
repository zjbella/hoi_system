"""Build a self-contained index of local films. No server, CDNs or remote assets."""

import argparse
import csv
import json
import re
import subprocess
from fractions import Fraction
from pathlib import Path

# Group 0 is reserved for results made by the new controller. Keep policies,
# visual hypotheses and measured physics distinct even if filenames change.
MAIN = {
    "external": "独立推理 · 每个目标只执行一个候选",
    "transfer": "连续目标 · 四种选择方法",
    "flow": "连续目标 · 生成候选预览",
    "free": "外部初态 · 按目标选择",
    "changed": "冻结接触请求 · 只换目标",
    "switch": "冻结终点 · 只换请求",
    "generated": "外部初态 · 生成候选预览",
    "weights": "固定请求 · 改变重量",
    "final": "同源 A、跨示范 B、先验、重复 A",
    "same_a": "三个学生 · 同源 A",
    "same_b": "三个学生 · 跨示范 B",
    "source": "学习成功请求还是实测轨迹",
    "teacher": "Teacher · 每个示范家族的第一条",
}
GROUPS = [
    "新执行器与闭环",
    "Teacher 与物理诊断",
    "旧执行器闭环预实验",
    "历史权重与原始对照",
]
NAMES = {
    "rollout4_sym": "物理示范 · PPO 镜像增强 · Teacher",
    "rollout4_distill": "物理示范 · 蒸馏组 · Teacher",
    "rollout4_distill_student1": "物理示范 · Student1 · A / B / 重复 A",
    "rollout4_distill_student2": "物理示范 · Student2 · A / B / 重复 A",
    "rollout4_distill_program": "物理示范 · Student3 · A / B / 重复 A",
    **{f"final26_{archive}_v0{i}":f"纯跟踪最终权重 · {name}评测 · v0{i}" for archive,name in [("source","原始示范"), ("rollout","物理示范")] for i in range(5)},
    **{f"onehand26_v0{i}": f"单手 · 原始示范与物理回放 · v0{i}" for i in range(5)},
    **{f"cycle26_v0{i}": f"双手 · 3BC 物理反馈前后 · v0{i}" for i in range(5)},
    **{
        f"paired2000_v0{i}": f"T2000 · 原始示范与两组 Teacher · 变体 {i + 1}/5"
        for i in range(5)
    },
    "paired_current": "12 月 26 日 · PPO T2300 与指节监督 T2050 · 变体 1/5",
    **{
        f"paired_current_v0{i}": f"12 月 26 日 · PPO T2300 与指节监督 T2050 · 变体 {i + 1}/5"
        for i in range(1, 5)
    },
    "reference_final": "同起点最终对照 · 示范、纯 PPO、指节与受力面监督",
    "link1000": "T1000 · 参考初速和终止帧已对齐",
    "same_start1000": "T1000 · 旧版零初速和原始时长",
    "ref_control": "纯 PPO 镜像增强 · 最终权重",
    "ref_main": "指节姿态和受力面监督 · 最终权重",
    "teachers": "训练早期 · T100、T200、T400",
    "teachers2": "训练进展 · T400、T800、T1600",
    "teacher_single": "单手跟踪 · 示范与训练变体",
    "teacher_swap": "Grip Teacher · 示范和实测手形互换",
    "teacher_swap_final": "新 Teacher · 示范和实测手形互换",
    "teacher_servo": "Grip Teacher · 腕部位置反馈干预",
    "teacher_motors": "Grip Teacher · 特权驱动干预",
    "teacher_motors_final": "新 Teacher · 特权驱动干预",
    "teacher_control": "同预算 Teacher 对照",
    "teacher_dual600": "双手留出配对 · T400、T600",
    "early_teacher": "历史 Teacher 与 T100",
    "grip_profiles": "单手 · 三种物理设置",
    "physics_check": "惯量与质量修正",
    "restart": "接触附近重置 · 动作初始化",
    "old_single": "历史 Teacher · 单手示范",
    "old_dual": "历史 Teacher 与学生 · 双手",
    "old_fixed_modes": "同请求换目标 · C0 和 C4",
    "old_modes_1_3": "同请求换目标 · C1 和 C3",
    "old_modes_2_6": "同请求换目标 · C2 和 C6",
    "old_modes_5_7": "同请求换目标 · C5 和 C7",
    "old_generated": "首轮先验生成预览",
    "old_transfer": "首轮物理执行",
    "pilot_free": "外部初态 · 按目标选择",
    "pilot_free_gen": "外部初态 · 生成候选预览",
    "pilot_free_mode": "固定请求 · 平移、举高、转向",
    "pilot_free_src": "固定目标 · 交叉替换请求",
    "pilot_contacts": "同源 A、跨示范 B、先验、重复 A",
    "wrist_tactile": "复测 · 实际接触点随请求改变多少",
    "pilot_load": "同一请求 · 0.82 到 2.53 kg",
    "pilot_r2": "闭环前后 · 规则、先验与两轮反馈",
    "pilot_ablate": "去目标、质量或效果监督",
    "pilot_ablate_open": "生成消融 · 预览",
    "pilot_sources": "成功请求与实测轨迹 · 举升",
    "pilot_sources_open": "成功请求与实测轨迹 · 预览",
}


def info(p, verify=False):
    stem = p.stem
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", stem):
        raise ValueError(f"Invalid film name: {stem!r}")
    rows = json.loads(p.with_suffix(".json").read_text())
    tag = "T1000" if stem == "same_start1000" else stem
    for parent in ("evidence", "outputs/eval"):
        audit = p.parent.parent / parent / tag / "phase.csv"
        if not audit.is_file():
            continue
        with audit.open() as f:
            by_host = {int(r["id"]): r for r in csv.DictReader(f)}
        for row in rows:
            m = by_host[row["host"]]
            assert m["motion"] == row["name"]
            state = ["无", "左手", "右手", "双手"]
            if m["cue"] == "3":
                row["note"] = "双手提示"
            elif m.get("both_post_cue") == "1":
                row["note"] = state[int(m["cue"])] + "提示 · 后续转双手"
            elif m.get("both_pre_cue") == "1":
                row["note"] = state[int(m["cue"])] + "提示 · 此前用双手"
            else:
                row["note"] = state[int(m["cue"])] + "提示"
            row["audit"] = {
                k: float(m[k])
                for k in (
                    "onset",
                    "first_load",
                    "load_type",
                    "max_move_m",
                    "end_m",
                    "closest_m",
                    "goal",
                    "end",
                    "end_pose",
                    "timeout",
                )
            }
            row["audit"]["patch"] = "  ".join(
                m[s + "_patch_m"]
                for s in ("L", "R")
                if int(m[s + "_first"]) == int(m["first_load"])
            )
        break
    elapsed = 0
    assert rows and isinstance(rows, list)
    for r in rows:
        assert abs(r["start"] - elapsed) < 0.0002 and r["seconds"] > 0
        assert len(r["lengths"]) == len(r["titles"])
        elapsed += r["seconds"]
    fps = 0
    if verify:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate,nb_frames,duration",
            "-of",
            "json",
            str(p),
        ]
        s = json.loads(subprocess.check_output(cmd))["streams"][0]
        fps = float(Fraction(s["avg_frame_rate"]))
        if (
            abs(float(s["duration"]) - elapsed) > 0.001
            or abs(int(s["nb_frames"]) - elapsed * fps) > 0.01
        ):
            raise ValueError(f"Film and chapter times disagree at {stem}")
    if not fps:
        # Infer the 50-Hz rendering stride. Only used when ffprobe is unavailable.
        fits = [
            50 // i
            for i in (1, 2, 5)
            if all(
                abs((1 + (max(r["lengths"]) + i - 1) // i) * i / 50 - r["seconds"])
                < 1e-5
                for r in rows
            )
        ]
        if len(fits) != 1:
            raise ValueError(f"Use --verify for {stem}")
        fps = fits[0]
    key = next((k for k in MAIN if stem.endswith("_" + k)), None)
    if stem.startswith("cycle26_"):
        g = 0
    elif stem.startswith("pilot_") or stem == "wrist_tactile":
        g = 2
    elif stem.startswith("old_"):
        g = 3
    elif stem in NAMES or stem.startswith("teacher"):
        g = 1
    else:
        g = 0
    title = NAMES.get(stem, MAIN.get(key, stem))
    is_open = all("no physics" in r["note"].lower() for r in rows)
    if g == 0 and key and not stem.startswith("physics33_"):
        title += f" · {stem[: -1 - len(key)]}"
    return {
        "id": stem,
        "title": title,
        "seconds": round(elapsed, 3),
        "chapters": rows,
        "group": g,
        "fps": fps,
        "swap": stem.startswith("teacher_swap"),
        "oracle": stem.startswith(("teacher_motors", "teacher_servo")),
        "servo": stem.startswith("teacher_servo"),
        "preview": is_open,
    }


def build(directory, verify):
    movies = [
        info(p, verify)
        for p in sorted(directory.glob("*.mp4"))
        if p.with_suffix(".json").is_file() and not p.name.endswith(".tmp.mp4")
    ]
    if not movies:
        raise ValueError("No complete movies found")
    priority = [
        *(f"onehand26_v0{i}" for i in range(5)),
        *(f"cycle26_v0{i}" for i in range(5)),
        *(f"paired2000_v0{i}" for i in range(5)),
        "paired_current",
        *(f"paired_current_v0{i}" for i in range(1, 5)),
        "ref_main",
        "ref_control",
        "link1000",
        "same_start1000",
        "physics33_external",
        "physics33_transfer",
        "physics33_free",
        "physics33_final",
        "physics33_changed",
        "physics33_weights",
        "physics33_same_b",
        "physics33_same_a",
        "physics33_teacher",
        "teachers2",
        "teacher_control",
        "teacher_single",
        "teachers",
        "pilot_free",
        "pilot_free_mode",
        "pilot_load",
        "pilot_contacts",
        "pilot_r2",
    ]
    movies.sort(
        key=lambda v: (
            v["group"],
            priority.index(v["id"]) if v["id"] in priority else 100,
            v["id"],
        )
    )
    data = json.dumps(
        {"groups": GROUPS, "movies": movies}, ensure_ascii=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    template = Path(__file__).with_name("review.html").read_text()
    if (directory / "teacher_1226.html").is_file():
        template = template.replace(
            '<span id="count"',
            '<a href="teacher_1226.html" style="color:#64e4c2">进入 12.26 双 Teacher 对照页 ↗</a> <span id="count"',
        )
    if (directory / "feedback26.html").is_file():
        template = template.replace(
            '<span id="count"',
            '<a href="feedback26.html">单手与闭环报告 ↗</a><span id="count"',
        )
    output = directory / "index.html"
    output.write_text(template.replace("__LOCAL_MANIFEST__", data), encoding="utf-8")
    print(
        f"{output}: {len(movies)} films, {sum(len(m['chapters']) for m in movies)} comparisons, {sum(m['seconds'] for m in movies) / 60:.1f} minutes"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=Path("films"))
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Require ffprobe duration and frame count to agree with chapter marks",
    )
    args = parser.parse_args()
    build(args.directory, args.verify)
