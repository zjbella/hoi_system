# HOI 训练与生成闭环

工作目录为 `rp-5090:~/zhangjin/hoi_system`。从这个目录执行下列命令。所有代码在一个 Git 库里。Isaac Lab、active-adaptation 及已有的 WEAVE 数据仍使用服务器上的共享依赖。

## 日常入口

```bash
cd ~/zhangjin/hoi_system
./hoi help
./hoi check
./hoi generate outputs/pilot_v2/free/input.npz outputs/kd28/updated outputs/my_prediction --k 4 --seed 49152
```

`check` 只用 CPU，校验 WEAVE 与 bank 的动作名、GenRL 实际导入路径、冻结执行器哈希、训练及测试记录、选择器输出和掌心几何。`generate` 从初态、质量、时序及目标生成候选，按模型得分每组选择一条，输出 `pool.npz`。指定新的输出目录。它不会启动仿真。

| 模块 | 代码 | 资源 |
|---|---|---|
| Isaac Lab 环境、指节受力、接触请求 | `cfg/task`、`src/hoi1`、`src/hoi_geometry` | `data`、`src/assets`、`outputs/rollout4/inputs` |
| Teacher 到 Student3A | `src/hoi1_learning/ppo_distill.py`、`scripts/distill28.sh` | `outputs/<TAG>/<stage>/final.pt` |
| 原始 Flow Matching 与预接触生成 | `genrl/src/genrl`、`genrl/configs`、`genrl/scripts` | `genrl/assets`、`genrl/outputs` |
| 物体运动效果与选择 | `scripts/effect_flow.py`、`generate.py`、`select_rank.py` | `outputs/kd28/updated/{response_flow,effects,execution}.pt` |
| 物理执行与离线反馈 | `scripts/loop_eval.py`、`her_cycle.sh`、`intent_cycle.sh`、`selection_cycle.sh`、`preview_cycle.sh` | `outputs/loops/<run>` |

## 执行器

四阶段示例使用独立实验名。默认 Teacher 从随机初始化直接训练 1600 轮，首轮即启用持续受力对夹奖励，权重 2.0。无需父权重或额外 600 轮。历史两段式实验保留用于比较。当前训练无需重复启动。每张卡 4096 环境，默认使用 smalltable_rollout.npz 对应的接触库。Student2 和 Student3A 使用 45% 的跨示范采样概率。Student3A 在脚本中的阶段名为 `student3`。

```bash
set -e
export CARDS=0,1,2,3 NENV=4096 TAG=example_four_stage
for stage in teacher student1 student2 student3; do
    ./hoi stage "$stage"
done
```

使用 27 维手掌条件时，对三个学生设置 `PALM27=1`。若从已有 Grip 权重开始，用 `PALM27=1 TAG=example_palm ./hoi stage student1 outputs/grip_contact28/teacher/final.pt` 并保持同一实验名和条件依次调用 student2、student3。单独的限时夹持实验入口是 `scripts/grip_contact.sh`，详见 [Grip 说明](GRIP_CONTACT28.md)。

正在续训的两组分别记录到 `outputs/distill28_resume29` 和 `outputs/palm28_resume29`，中断前的日志仍在 `outputs/distill28` 和 `outputs/palm28`。查看最近进度可用 `tail -c 240 outputs/palm28_resume29/student2.log`。

## 闭环

原始 GenRL 项目保留自己的 [README](genrl/README.md) 与训练依赖。当前闭环的条件生成使用 Effect Flow，并调用 GenRL 的运动学与几何模块。预训练模型与执行器匹配关系由校验和验证。默认使用已校准的双手 3BC 权重，9 维与 Palm27 新策略需要另行采集反馈和校准，不能直接替换旧策略并沿用其成功概率。

完整实验需要一张空闲 GPU 和充足磁盘空间。下例会创建新目录并依次跑 HER、短时运动意图、候选排序和预演偏好蒸馏。初始模型目录默认 `outputs/geom28/updated`，可以通过 `BASE_FLOW` 指定。每次启动用新名字。中断后可按下面的阶段命令定位原目录续跑。

```bash
CARD=6 ./hoi loop experiment01
```

```bash
export CARD=6
d=outputs/loops/experiment01
bash scripts/her_cycle.sh "$d/her"
bash scripts/intent_cycle.sh "$d/intent" "$d/her"
bash scripts/selection_cycle.sh "$d/select" "$d/intent/updated"
bash scripts/preview_cycle.sh "$d/preview" "$d/select"
```

## 历史数据和复原

- 旧工作树的输出已经迁至 `outputs/history/{aligned,bank,exec,hand,loop,rollout_bc}`。旧权重中记录的绝对路径由 `scripts/artifact_paths.py` 在读取时映射，保留原文件与预登记哈希。
- 旧代码分支仍保存在相邻的 `object_hoi_generator_minimal` 仓库中。原始提交清单和 Git bundle 在 `outputs/migration29`。可用 `git bundle list-heads outputs/migration29/legacy.bundle` 查看。
- GenRL 原提交为 `3691a5d`，额外保留了原本未跟踪的 `scripts/prepare_transfers.py`。`~/zhangjin/genrl` 是兼容链接。新代码由 `hoi_system` 统一管理。
- `outputs`、实际数据和网格不全部进入 Git。迁移到新机器时要连同这些文件和环境依赖一起迁移。旧日志中的路径只反映当时的布局。
