"""Reproduce the same held-out tables for each frozen checkpoint from its own reports.

Only the standard library is needed. Never consume the training partition here.
"""

import argparse
import json
from pathlib import Path

ACTORS = {
    "program": "新版 Student3",
    "student2": "新版 Student2",
    "wrist": "旧版 3BC 预实验",
}
METHODS = {
    "rule": "按任务固定选取",
    "anchor_effects": "示范先验 + 效果排序",
    "response_effects": "第一轮 + 效果排序",
    "updated_uniform": "第二轮均匀抽一个",
    "updated_geometric": "第二轮几何筛选",
    "updated_score": "第二轮分类排序",
    "updated_effects": "第二轮效果排序",
}


def pct(rate):
    return "—" if rate is None else f"{rate * 100:.1f}"


def pair(r):
    if r is None or r.get("delta") is None:
        return "—"
    return f"{100 * r['delta']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]"


def table(lines, header, rows):
    lines.extend(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)])
    for r in rows:
        assert len(r) == len(header)
        lines.append("| " + " | ".join(map(str, r)) + " |")
    lines.append("")


def report(root, actor):
    def read(p):
        return json.loads((root / (p + ".json")).read_text())

    def summary(c):
        return read(f"{c}/{actor}_summary")["held"]

    cohort = summary("coverage")
    main = cohort["overall"]
    assert main["cases"] == 150
    out = [
        f"# {ACTORS[actor]}的物理评测",
        "",
        "主测试含 5 个留出示范家族、25 个双手初态，每个初态配平移、举升、转向各一个目标及两档质量。每个生成器每次提 8 个候选，选择先于物理执行。下表为百分比。均匀抽取报告同批 8 个候选的均值。早期回放未记录的项目用横线标出。第一张表给出仿真审计值，拒绝执行计为失败的差值见第二张表。",
        "",
    ]
    header = [
        "方法",
        "命中",
        "联合",
        "首次联合",
        "稳定",
        "结束稳定",
        "放稳",
        "跌倒",
        "举升保持",
        "结束举升",
    ]

    def row(g, m):
        return [
            pct(g["rows"][m].get(metric))
            for metric in (
                "contact",
                "joint",
                "first_joint",
                "stable",
                "end_stable",
                "quiet_end",
                "fall",
            )
        ]

    table(
        out,
        header,
        [
            [
                v,
                *row(main, m),
                *[
                    pct(cohort["lift"]["rows"][m][k])
                    for k in ("supported_lift", "end_supported")
                ],
            ]
            for m, v in METHODS.items()
        ],
    )
    abstain = [
        f"{name} {round(main['cases'] * main['rows'][m]['no_valid'])}"
        for m, name in METHODS.items()
        if m.endswith("_effects")
    ]
    out.extend(
        [
            "命中要求在指定窗口内双手都在 8 cm 区域内连续受力 3 帧。联合还要在命中后达到 15 cm 和 0.4 rad 以内。首次联合要求在首次连续双手受力后 0.10 秒内已经满足区域条件，且此回合没有跌倒。稳定要求连续达标 0.50 秒且没有跌倒，结束稳定只看最后 0.50 秒。举升保持要求桌子最低点升高至目标增量 70%，倾斜误差小于 0.7 rad，连续 0.20 秒中至少 8 帧两手都受力，并满足指定接触且没有跌倒。",
            "",
        ]
    )
    audit = root / "coverage" / f"{actor}_contact_audit.json"
    if audit.is_file():
        check = json.loads(audit.read_text())
        table(
            out,
            [
                "标称质量下的命中次数",
                "总数",
                "8 cm",
                "5 cm",
                "3 cm",
                "8 cm 且 0.2 秒",
                "每手至少两根手指",
            ],
            [
                [
                    METHODS[k],
                    *[
                        v[t]
                        for t in (
                            "n",
                            "timed_8cm_1N",
                            "timed_5cm_1N",
                            "timed_3cm_1N",
                            "timed_8cm_200ms",
                            "two_digits_each",
                        )
                    ],
                ]
                for k, v in check.items()
            ],
        )
    out.extend(
        [
            "举升两列仅统计 50 个举升条件。没有通过几何筛查的任务数为"
            + "，".join(abstain)
            + "。放稳指结束稳定且最后半秒位姿漂移较小，举升任务另需支撑。",
            "",
            "## 同一任务上的配对差值",
            "",
            "第二轮效果排序减去各对照，单位为百分点。括号为按家族重采样 4,000 次的 95% 描述性区间。每个留出家族仅贡献一个独立组。",
            "",
        ]
    )
    rows = []
    for m, title in METHODS.items():
        if m == "updated_effects":
            continue
        key = "updated_effects vs " + m
        vals = main["contrasts"][key]
        rows.append(
            [
                title,
                pair(vals["delivered_stable"]),
                pair(vals["delivered_joint"]),
                pair(cohort["lift"]["contrasts"][key]["delivered_supported_lift"]),
            ]
        )
    table(out, ["对照", "稳定", "联合", "举升保持"], rows)
    out.extend(
        [
            "## 任务难度与可补救失败",
            "",
            "各行均为第二轮效果排序。下表最后两行另取其他任务分布，包含与主测试重合的起点，不合并样本数。",
            "",
        ]
    )
    groups = [
        (title, cohort[k])
        for k, title in (
            ("xy", "平移"),
            ("lift", "举升"),
            ("yaw", "转向"),
            ("mass_1.00", "标称质量"),
            ("mass_1.50", "1.5 倍质量"),
        )
    ]
    groups.extend((k, summary(k)["overall"]) for k in ("transfer", "oblique"))
    table(
        out,
        ["任务", "数量", *header[1:8]],
        [[k, d["cases"], *row(d, "updated_effects")] for k, d in groups],
    )
    o = main["opportunities"]
    table(
        out,
        ["结果", "已选成功", "同池另有成功", "仅别池成功", "均未观测到成功"],
        [
            [
                title,
                *[
                    o[k][v]
                    for v in (
                        "selected",
                        "other_own",
                        "other_pool_only",
                        "none_observed",
                    )
                ],
            ]
            for k, title in (
                ("joint", "联合"),
                ("stable", "稳定"),
                ("quiet_end", "放稳"),
            )
        ],
    )
    out.extend(
        [
            "候选的实际执行只用于事后分析。一次没有成功无法证明一个方案不可执行。",
            "",
            "## 同源与跨示范",
            "",
            "19 对配对初态，A 为同源，B 为另一示范经桌子坐标对齐的请求。重复 A 检验接触动力学带来的分歧。下表为次数。",
            "",
        ]
    )
    matched = read(f"matched/{actor}_diagnosis")["held"]
    table(
        out,
        ["请求", "命中", "首次区域", "联合", "首次联合", "稳定", "结束稳定"],
        [
            [
                v,
                *[
                    matched[k][m]
                    for m in (
                        "contact",
                        "first_region",
                        "joint",
                        "first_joint",
                        "stable",
                        "end_stable",
                    )
                ],
            ]
            for k, v in (
                ("native", "同源 A"),
                ("donor", "跨示范 B"),
                ("prior_first", "先验"),
                ("native_repeat", "重复 A"),
            )
        ],
    )
    out.extend(
        [
            f"A 和 B 都联合成功 {matched['paired']['joint']['both']} 对，均稳定 {matched['paired']['stable']['both']} 对。A 和重复 A 的联合成功不一致 {sum(matched['repeat']['joint'][k] for k in ('a_only', 'b_only'))} 对。",
            "",
        ]
    )
    if actor != "wrist":
        pref = read(f"matched/{actor}_preference")
        rows = []
        for condition, title in (
            ("first_dual", "首次双手受力"),
            ("timed_dual", "窗内首次双手受力"),
        ):
            d = pref[condition]
            p = d["requested"]
            b = d["sham_B_is_repeat_A"]
            rows.append(
                [
                    title,
                    p["both_loaded"],
                    p["both_prefer_own"],
                    b["both_prefer_own"],
                    p["both_margin_2cm"],
                    p["own_and_joint_both"],
                ]
            )
        table(
            out,
            [
                "测量时刻",
                "两次可测",
                "都更靠近各自请求",
                "重复 A 假作 B",
                "均优于另一请求 2 cm",
                "各自更近且均联合",
            ],
            rows,
        )
    out.extend(
        [
            "## 目标、负载和效果的消融",
            "",
            "固定噪声和候选数。消融在 transfer 的 19 个双手初态上进行。均匀列只看生成分布，重排列包含选择器的贡献。",
            "",
        ]
    )
    rows = []
    for src, variants in (
        (
            "causal",
            [
                ("no_goal", "无目标输入"),
                ("no_mass", "无质量输入"),
                ("no_effect", "无效果监督"),
                ("full", "完整"),
            ],
        ),
        (
            "sources",
            [
                ("requested", "请求片段"),
                ("realized", "实测片段"),
                ("mixture", "等量混合"),
            ],
        ),
    ):
        s = read(f"{src}_transfer/{actor}_ablations")["held"]["all"]
        for k, v in variants:
            rows.append(
                [
                    v,
                    s["n"],
                    *[
                        pct(s["methods"][k + "_" + selector][outcome])
                        for selector in ("uniform", "refreshed")
                        for outcome in ("joint", "stable")
                    ],
                ]
            )
    table(
        out,
        ["生成训练", "任务数", "均匀联合", "均匀稳定", "重排联合", "重排稳定"],
        rows,
    )
    out.extend(
        [
            "## 物体响应与承载",
            "",
            "连续目标上，预测与接触后的实测状态作比较。预测误差按有效接触帧计算，未命中场景单独反映在任务指标里。",
            "",
        ]
    )
    f = read("forecast/coverage")["conditional_on_contact"]
    table(
        out,
        [
            "时间",
            "有效样本",
            "位移 cm",
            "角度 °",
            "无请求输入位移 cm",
            "静止假设位移 cm",
        ],
        [
            [
                f"{int(t) * 0.02:.1f} s",
                f["effects"][t]["samples"],
                *[
                    f"{f[key][t][m]:.2f}"
                    for key, m in (
                        ("effects", "translation_cm"),
                        ("effects", "angle_deg"),
                        ("no_mode", "translation_cm"),
                        ("static", "translation_cm"),
                    )
                ],
            ]
            for t in ("15", "30", "50")
        ],
    )
    cond = read(f"coverage/{actor}_consequences")["updated"]["chosen"]
    vals = cond["paired"]
    out.extend(
        [
            f"生成器自身给出的效果在已选 {cond['trials']} 条中有 {cond['observed']} 条可作配对比较。错配取同条件下另 7 个候选的预测。",
            "",
        ]
    )

    def value(x):
        return "—" if x is None else f"{x:.3f}"

    table(
        out,
        ["对应误差", "原预测", "错配预测"],
        [
            [name, value(vals[k]["error"]), value(vals[k]["other"])]
            for k, name in (
                ("translation_cm", "位移 cm"),
                ("rotation_deg", "角度 °"),
                ("held_cm", "持续升高 cm"),
                ("loaded_seconds", "受力 s"),
            )
        ],
    )
    load = read("payload/summary")
    table(
        out,
        ["桌子质量 kg", "固定请求", "只重新排序", "重新生成和排序", "按支撑选择"],
        [
            [
                f"{kg:.2f}",
                *[
                    pct(load["method"][k]["supported_lift"][i])
                    for k in ("fixed", "rerank", "regenerate", "support")
                ],
            ]
            for i, kg in enumerate(load["mass_kg"])
        ],
    )
    stress = read("stress/summary")
    out.extend(
        [
            f"上表为举升保持率。另将 {load['fixed_cues']} 条请求逐档复测，其中 {load['always_supported']} 条始终支撑，{load['never_supported']} 条从未支撑，{load['nonmonotone_fixed']} 条响应不单调。",
            "",
            f"固定请求复用测试有 {stress['same_mode_cells']} 个初态、请求和质量组合。每组 {stress['repeats_per_mode_mass']} 次扰动，{stress['both_ever_under_same_perturbation']} 组在同一扰动下至少一次既能低位移动又能举升，{stress['both_reliable']} 组至少 9 次两者都成功。",
            "",
        ]
    )
    if "calibration" in load:
        out.extend(
            [
                "对同一请求只改质量，比较真实质量与总填标称质量时的事件预测。Brier 分数为预测与 0/1 结果的均方差，越低越好。差值取标称减实际，按起点家族配对。只在物理成败发生变化的载荷对上检查排序，平局记一半。",
                "",
            ]
        )

        def load_row(k, title):
            v = load["calibration"][k]
            diff = v["reduction"]
            return [
                title,
                f"{v['brier']:.4f}",
                f"{v['nominal_brier']:.4f}",
                f"{diff['delta']:+.4f} [{diff['lo']:+.4f}, {diff['hi']:+.4f}]",
                v["flipped_pairs"],
                pct(v["ordered"]),
            ]

        table(
            out,
            [
                "固定请求",
                "实际质量",
                "标称质量",
                "误差减少",
                "不同结果对数",
                "顺序正确 %",
            ],
            [
                load_row(k, title)
                for k, title in (
                    ("supported_lift", "举升保持"),
                    ("end_supported", "结束举升"),
                    ("joint", "联合"),
                    ("stable", "稳定"),
                )
            ],
        )
    return "\n".join(out)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("actor", choices=list(ACTORS))
    a.add_argument("output", type=Path)
    p = a.parse_args()
    text = report(p.root, p.actor)
    p.output.parent.mkdir(parents=True, exist_ok=True)
    p.output.write_text(text, encoding="utf-8")
