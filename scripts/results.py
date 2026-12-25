"""Summarize held-out task families and paired outcomes without aggregating train and test."""

from pathlib import Path
import sys
import numpy as np


def analyse(d, actor="wrist"):
    p = np.load(d / "pool.npz")
    m = np.load(d / (actor + ".npz"))
    score = np.load(d / (actor + "_selected.npz"))["scores"]
    k = int(p["lane"].max()) + 1
    group = np.flatnonzero(p["split"] == 2).reshape(-1, k)
    g = group[:, 2:]

    def top(s):
        return g[np.arange(len(g)), s[g].argmax(1)]

    j = top(score)
    keys = ("contact", "goal", "joint", "stable", "end_stable", "fall")
    print("\n###", d.name, "·", actor, "\n")
    print("|请求|回合|接触|达标|联合|稳定|末尾稳定|跌倒|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, i in [
        ("A", group[:, 0]),
        ("B", group[:, 1]),
        ("所有候选", g),
        ("几何排序", top(p["quality"])),
        ("学习排序", j),
    ]:
        print(
            "|",
            name,
            "|",
            i.size,
            "|",
            "|".join(str(int(m[a][i].sum())) for a in keys),
            "|",
        )
    print(
        "\n候选中至少有一个能联合成功的任务共", int(m["joint"][g].any(1).sum()), "个。"
    )
    print("\n|示范家族编号|任务数|所选联合成功|全部候选联合成功|")
    print("|---|---:|---:|---:|")
    families = p["host"][j] // 5
    for fam in np.unique(families):
        sel = families == fam
        print(
            "|",
            fam,
            "|",
            int(sel.sum()),
            "|",
            int(m["joint"][j[sel]].sum()),
            "|",
            int(m["joint"][g[sel]].sum()),
            "/",
            g[sel].size,
            "|",
        )
    dif = m["joint"][j] * 1.0 - m["joint"][g].mean(1)
    # Cluster bootstrap: five related variants are not five independent families.
    rng = np.random.default_rng(43)
    members = np.unique(families)
    ix = rng.integers(0, len(members), (10000, len(members)))
    totals = np.array([dif[families == f].sum() for f in members])
    count = np.array([(families == f).sum() for f in members])
    boot = totals[ix].sum(1) / count[ix].sum(1)
    print(
        "\n学习选择相对均匀随机的联合成功率差为 %.1f 个百分点。按家族重采样的 95%% 区间为 [%.1f, %.1f]，仅用于探索。"
        % (100 * dif.mean(), *np.percentile(100 * boot, [2.5, 97.5]))
    )
    return p["host"][j], m["joint"][j], m["stable"][j], p["lane"][j]


if __name__ == "__main__":
    print("# G1 小桌双手物理实验\n")
    print(
        "仅汇总留出集。所有候选一行按每个任务 8 个候选计数，其他行每任务 1 次。关节中心命中不计入受力接触判定。"
    )
    results = {k: analyse(Path(k)) for k in sys.argv[1:]}
    if len(results) > 1:
        print("\n### 配对比较\n")
        for k, (host, hit, stable, lane) in results.items():
            for l, (other, hit2, stable2, lane2) in results.items():
                if k >= l or not np.array_equal(host, other):
                    continue
                print(
                    "-",
                    Path(k).name,
                    "→",
                    Path(l).name,
                    "联合新增",
                    int((~hit & hit2).sum()),
                    "丢失",
                    int((hit & ~hit2).sum()),
                    "稳定新增",
                    int((~stable & stable2).sum()),
                    "丢失",
                    int((stable & ~stable2).sum()),
                )
