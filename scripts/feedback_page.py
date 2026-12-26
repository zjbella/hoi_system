"""Bundle local recordings and machine-generated counts. No web dependency."""

import argparse
import html
import json
from pathlib import Path
from review import info


def table(head, rows):
    def cells(tag, values):
        return (
            "<tr>"
            + "".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in values)
            + "</tr>"
        )

    return (
        '<div class="scroll"><table>'
        + cells("th", head)
        + "".join(cells("td", r) for r in rows)
        + "</table></div>"
    )


def link(tag, n, label):
    return f"""<button onclick="load('{tag}',{n - 1});document.querySelector('header').scrollIntoView()">{label} ↗</button>"""


def page(films, one, two):
    data = json.loads((one / "reach.json").read_text())
    results = json.loads((two / "test/report.json").read_text())
    fit = json.loads((two / "updated/training.json").read_text())
    groups = ["单手夹持 · 两份不同的参考", "双手闭环 · 同一外部目标"]
    movies = []
    for group, key in enumerate(["onehand26", "cycle26"]):
        for i in range(5):
            a = info(films / f"{key}_v0{i}.mp4", verify=True)
            a["group"] = group
            assert len(a["chapters"]) == 15
            for ep in a["chapters"]:
                if group:
                    ep["note"] = {"lift": "举起", "move": "移动", "rotate": "转向"}[
                        ep["note"].split()[0]
                    ] + " · 标称质量"
                else:
                    ep["note"] = (
                        "左手" if ep["note"].startswith("L") else "右手"
                    ) + " · 两组各自跟踪示范"
            movies.append(a)
    manifest = json.dumps(
        dict(groups=groups, movies=movies), ensure_ascii=False
    ).replace("<", r"\u003c")
    text = (
        Path(__file__)
        .with_name("review.html")
        .read_text()
        .replace("__LOCAL_MANIFEST__", manifest)
    )
    text = text.replace("G1 · 小桌交互实验回放", "G1 · 单手诊断与双手离线反馈")
    text = text.replace(
        '<span id="count"',
        '<a href="index.html">所有回放</a> <button onclick="load(\'onehand26_v00\',0)">单手</button> <button onclick="load(\'cycle26_v00\',0)">双手</button> <span id="count"',
    )
    text = text.replace(
        "</style>",
        """#findings{max-width:1260px;margin:1rem auto;padding-bottom:3rem;line-height:1.8}
#findings h2{margin-top:1.6rem;font-size:1.3rem;color:var(--mint)}
#findings p{color:#bdd0e2;max-width:92ch}
#findings table{width:100%;text-align:right;white-space:nowrap;border-collapse:collapse}
#findings th,#findings td{border-bottom:1px solid #293a50;padding:7px 10px}
#findings th{color:#aac1da;font-size:.9rem;font-weight:500}#findings td:first-child,#findings th:first-child{text-align:left}
#findings button{margin:2px 7px 2px 0;color:var(--lemon)}.scroll{overflow:auto}
#findings tr:hover{background:#142438}
#findings tr:nth-child(odd) td{background:#0d1828}#findings td{font-variant-numeric:tabular-nums}
</style>""",
    )
    text = text.replace(
        "  const a=row.audit;",
        """  $("hint").textContent=item.group===0 ?
    "左三列依次是原始示范、已停纯 PPO、已停指节监督。右两列是物理 rollout 示范及 SuperMimic。每组跟踪自己的示范，绿灯为该指节受力超过 1 N。" :
    "左至右为示范先验、反馈更新前、反馈更新后。蓝框是同一目标，xy 为物体系请求点。Load gap 为该手受力点离请求点的最近距离，off 表示此帧没有有效受力点。";
  const a=row.audit;""",
    )
    labels = {
        "stopped_control": "已停纯 PPO · 原始",
        "stopped_main": "已停指节监督 · 原始",
        "d4_source": "d4d14199 · 原始",
        "d4_rollout": "d4d14199 · rollout",
    }
    rows = []
    parts = []
    for k, name in labels.items():
        v = data[k]
        rows.append(
            [
                name,
                v["loaded"],
                v["together"],
                v["ref_opposition"],
                v["opposed"],
                v["matched_opposition"],
                v["pinch_goal"],
                v["target_hit"],
                v["common_hit"],
                v["goal_end"],
            ]
        )
        parts.append(
            [
                name,
                v["touch_root_n"],
                v["touch_root"],
                v["touch_obj"],
                v["touch_wrist"],
                v["touch_wrist_deg"],
                v["touch_relative"],
                v["touch_hand_shape"],
                v["after_relative"],
            ]
        )
    view = '<section id="findings"><h2>01　单手夹持与位姿误差</h2>'
    view += "<p>75 个单手提示中有 60 条全程单手。前两行用 Isaac Lab，后两行用 Newton。两引擎物理参数和训练数据不同，不能用于独立比较算法优劣。视频从真实仿真状态重绘，未二次物理执行。</p>"
    view += table(
        [
            "策略与示范",
            "指定手受力",
            "拇指与其他指同受力",
            "示范对夹",
            "实测对夹",
            "复现指定对夹",
            "对夹后达标",
            "自身目标",
            "原始目标",
            "末帧达标",
        ],
        rows,
    )
    view += "<p>接触计数均要求连续 3 步。从指定手的示范初触前 0.2 秒检查至提示后 1.2 秒。对夹要求有力的拇指和其他手指落在法向相对的桌面或桌腿表面，未要求复现特定指节。几何面用五个包围盒估计。示范对夹根据有标记的指节及最近表面判断。复现指定对夹还要求同一帧对应指节实际受力超过 1 N，接触点距对应指节不超过 8 厘米，方向与对应表面相符。达标要求位置与目标相距不超过 15 厘米，同步旋转误差不超过 0.4 弧度。各组使用相同目标帧编号。</p>"
    view += table(
        [
            "示范初触时的中位数",
            "存活数",
            "骨盆 cm",
            "桌子 cm",
            "腕 cm",
            "腕角 °",
            "指节相对桌 cm",
            "指节相对腕 cm",
            "0.2 秒后相对桌 cm",
        ],
        parts,
    )
    view += (
        "<p>每次对比均取该示范指定手的首个标记帧。相对腕的指节误差同时消除了腕的位置和朝向差异。已提前终止的回合不参与后续帧误差统计。切换原始数据后 d4 在初触后 0.2 秒仅剩 "
        + str(data["d4_source"]["after_root_n"])
        + " 条可比较。</p>"
    )
    view += (
        "<p>停训主线在全部 210 条动作中未检出动作编号、标签或帧号错位。初触前 0.2 秒，手指相对桌子的误差已经达到 "
        + str(data["stopped_main"]["before_relative"])
        + " 厘米。若在几何分析中消除腕部位姿差异，初触时剩余手形误差为 "
        + str(data["stopped_main"]["touch_hand_shape"])
        + " 厘米。这个计算没有重跑物理，不能据此认定修正腕部就能成功。</p>"
    )
    view += (
        link("onehand26_v03", 1, "v03 · 01　SuperMimic 单手带走桌子")
        + link("onehand26_v00", 1, "v00 · 01　桌子被拖动，姿态偏差仍大")
        + link("onehand26_v00", 9, "v00 · 09　两组 Isaac 桌子翻倒")
    )
    view += "<h2>02　冻结 Student3BC，离线更新双手生成器</h2>"
    view += f"<p>从 {fit['contexts']} 个训练场景采集 {fit['requests']} 个候选，获得 {fit['pairs']} 对同任务偏好。更新条件流模型，固定执行器和选择器。评测包含 5 个留出动作家族、每个 5 个初态、3 种目标、2 档质量。录像保留标称质量全部 75 个任务。样本相互关联。</p>"
    a = results["all"]
    line = []
    for k, title in [
        ("anchor", "示范先验"),
        ("parent", "更新前"),
        ("updated", "更新后"),
        ("repeat", "更新前重复执行"),
    ]:
        s = a[k] if k == "repeat" else a[k]["selected"]
        line.append(
            [title]
            + [
                s[f]
                for f in (
                    "contact",
                    "goal",
                    "joint",
                    "settled_joint",
                    "clean_hold",
                    "clean_end",
                    "fall",
                )
            ]
        )
    if (two / "live/play.json").is_file():
        s = json.loads((two / "live/play.json").read_text())
        line.append(
            ["更新后独立单次执行"]
            + [
                s[f]
                for f in (
                    "contact",
                    "goal",
                    "joint",
                    "settled_joint",
                    "clean_hold",
                    "clean_end",
                    "fall",
                )
            ]
        )
    view += table(
        [
            "每组 150 条",
            "命中区域",
            "曾到目标",
            "联合",
            "严格联合",
            "严格保持 0.5 秒",
            "保持至结束",
            "摔倒",
        ],
        line,
    )
    view += "<p>联合要求双手在指定时间窗内连续 3 步受力，且各有指节离请求区域中心不超过 8 厘米，然后到达目标。严格联合还要求首次双手受力后 0.1 秒内命中，提前移动不超过 5 厘米，手形及方向符合请求，且机器人没有摔倒。保持指物体位姿持续达标，不代表始终握持。</p>"
    view += (
        "<p>举起任务中，更新后有 "
        + str(results["lift"]["updated"]["selected"]["supported_lift"])
        + " 条满足受力举升条件，"
        + str(results["lift"]["updated"]["selected"]["settled_joint"])
        + " 条严格联合，只有 "
        + str(results["lift"]["updated"]["selected"]["clean_end"])
        + " 条在最后半秒持续达标。三项判据分别计数。单手和双手使用不同指标，双手严格联合仍未要求拇指对夹。</p>"
    )
    view += table(
        [
            "严格联合",
            "任务数",
            "示范先验",
            "更新前",
            "更新后",
            "更新前复测",
            "更新后任一候选可行",
        ],
        [
            [
                label,
                results[k]["parent"]["selected"]["n"],
                *[
                    results[k][j]["selected"]["settled_joint"]
                    for j in ("anchor", "parent", "updated")
                ],
                results[k]["repeat"]["settled_joint"],
                results[k]["updated"]["hindsight"]["settled_joint"],
            ]
            for k, label in [
                ("move", "移动"),
                ("lift", "举起"),
                ("rotate", "转向"),
                ("nominal", "标称质量"),
                ("heavy", "1.5 倍质量"),
                ("all", "全部"),
            ]
        ],
    )
    view += "<p>最后一列在仿真后查看 8 个候选有无任何一次成功，只给出可选空间，部署时无法预知。每个方法都事先锁定一个请求。复测与首次执行之间仍有波动。</p>"
    diff = a["feedback_vs_parent"]["settled_joint"]
    view += f"<p>同初态对比，更新后严格联合新增 {diff['gains']} 次、丢失 {diff['losses']} 次。全部候选逐个执行的结果为 {a['parent']['all_candidates']['settled_joint']} → {a['updated']['all_candidates']['settled_joint']} / 1200。单次执行复测沿用相同外部输入和采样噪声，只执行预选的一个请求。两次仿真存在差异，现有数据不足以确认稳定提升。</p>"
    view += (
        link("cycle26_v00", 2, "02　双手抬桌后有角度误差")
        + link("cycle26_v00", 3, "03　转向后松手")
        + link("cycle26_v00", 11, "11　三种方法均失衡")
        + link("cycle26_v00", 12, "12　到位后继续滑移")
    )
    view += "</section>"
    text = (
        text[: text.index("<footer>")]
        + view
        + text[text.index('<script type="application/json"') :]
    )
    (films / "feedback26.html").write_text(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--films", type=Path, default=Path("films"))
    p.add_argument("--reach", type=Path, default=Path("evidence/dec26/work"))
    p.add_argument("--cycle", type=Path, default=Path("evidence/cycle26"))
    a = p.parse_args()
    page(a.films, a.reach, a.cycle)
