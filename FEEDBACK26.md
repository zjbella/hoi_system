# 单手跟踪与双手物理反馈

在 rp-5090 的 `~/zhangjin/hoi_system` 下执行。框架位于同级的 active-adaptation、genrl、hoi_bank、weave24。训练和评估均使用本地日志。当前单手训练与已有 Student3BC 独立，不自动将新 Teacher 权重载入旧学生。

## 单手

已停的两条训练是旧纯 PPO 对照和指节监督主线。固定回放分别在 `outputs/eval/stopped_control`、`outputs/eval/stopped_main`。旧纯 PPO 去掉了手物相对位置和接触奖励，不能代表完整的 G1HoiObjNew。

新对照使用 `cfg/task/G1HoiObjNew.yaml` 与 active-adaptation 的 `ppo_symaug`。沿用原版手物相对误差核宽 10 cm、权重 4，接触强度在 5 N 饱和、权重 2。保留失联终止、手指速度正则、未来 1/2/4/8 帧和镜像增强。名为 goal 的观察组仅放未来物体参考位姿。训练中不实例化接触请求，不加载片段库，无终点目标输入。训练从示范第一帧启动，跟踪至序列末端或失败终止。

本实验固定 WEAVE 物理配置、Z 轴向上、按示范初速重置、按家族保留验证和测试动作。这些设置有别于原历史运行。两次训练各使用 8192 环境，采集长度 32，3200 次更新，各约 8.39 亿环境步。两份数据用去掉 __policy_rollout 后缀的唯一动作名对齐，原始 210 条、物理回放 209 条。后者缺少 028_v02，训练集分别 120 和 119 条，镜像另计。评估用原始示范的接触提示与同一目标帧号，分别计算自身目标和原始目标。评估额外加载只记录物理状态的观察项，不进入策略。

下列为复现命令。当前同名任务已启动，不要重复启动。固定评测不将训练中途权重当最终权重。

```bash
mkdir -p outputs/dec26/work
tmux new-session -d -s raw_teacher26 'ARCHIVE=source CARD=0 bash scripts/raw_teacher.sh raw26 >outputs/dec26/work/raw26.log 2>&1'
tmux new-session -d -s rollout_teacher26 'ARCHIVE=rollout CARD=1 bash scripts/raw_teacher.sh roll26 >outputs/dec26/work/roll26.log 2>&1'
tmux new-session -d -s raw_matrix26 'CARD=0 bash scripts/raw_cross.sh >outputs/dec26/work/matrix26.log 2>&1'
```

`raw_cross.sh` 等待两个 tmux 训练退出，验证 checkpoint_final.pt，然后按训练数据和回放数据交叉执行四组。已有同源结果会复用。数据写到 `outputs/eval/raw26_matrix/reach.csv`、`reach.json`。两套视频均按五种变体分卷，在 `outputs/films/final26_{source,rollout}_v0*.mp4`。任一训练未正常结束时会停止，不降级使用中间模型。

复现旧 SuperMimic 及停训对照的分析时，需已有本次停训轨迹、原始 WEAVE 文件和冻结评测帧号。

```bash
out=$PWD/outputs/dec26/work
newrl=../weave24/newrl
for archive in source rollout; do
  opts=()
  if [ "$archive" = rollout ]; then opts+=(--rollout); fi
  CUDA_VISIBLE_DEVICES=4 bash "$newrl/run24" "$PWD/scripts/newrl_teacher.py" historical/d4d14199/checkpoint_002000.pt "$out/d4_$archive.json" --legacy --record "${opts[@]}"
done
source scripts/env.sh
python scripts/reach_breakdown.py
for part in {0..4}; do python scripts/hand_recording.py "$part"; done
```

指定时刻仅一只手的 75 条中，60 条整段都只标记这一只手。表中同时给出纯单手子集。以指定手首次参考标签前 10 步至提示后 60 步为观察窗。对夹需连续 3 步，指定手拇指与至少一个其他手指受力均超过 1 N，接触点距桌子五盒近似表面不超过 12 mm，两法向内积小于 −0.3。复现指定对夹还检查参考激活指节、8 cm 邻域及法向一致性。这是受力与几何代理，不证明力闭合。旧 surface.csv 从提示前 10 步开始，统计窗更短，不能直接混入。位姿误差取示范初触时仍存活的轨迹，对指定手六个指节取平均再在轨迹间取中位数。目标要求同时满足 15 cm、0.4 rad。不同仿真器的接触测量不可直接用于归因算法差异。

## 双手

`outputs/cycle26` 保存已完成的一轮。下面用新目录复现，依赖此前训练好的 `outputs/pilot_v2/refreshed`、`outputs/pilot_v2/factor`、`outputs/support01` 和 `../hoi_bank/outputs/extend_bc_wrist/final.pt`。固定旧 Student3BC 的 21 维命令及筛选模型。模型输入为初始机器人、桌子的位姿与速度、关节状态、桌子目标位姿、质量和时钟。生成部分用项目内的条件流和 genrl 的运动几何工具，更新的是压缩表示上的条件流，并未微调原始 genrl 大模型。短片段大小 13 × 71，辅助输出是接触后 0.3 秒物体平移和旋转、受力举升和负载时长。没有新物体几何训练。

```bash
source scripts/env.sh
root=outputs/feedback_replica
CARD=4 bash scripts/bimanual_cycle.sh "$root"
python scripts/cycle_inputs.py "$root"
CHECK_CHOICE="$root/test" CARD=4 bash scripts/execute_3bc.sh "$root" "$root/external.npz" "$root/live"
python tests/teacher_cycle_test.py "$root"
```

1. 对 366 个训练任务各生成 8 个片段，由冻结的 Student3BC 物理执行。相同场景只保留一个有可信运动效果、且分差超过 0.6 的优劣对。记录失败，全部失败时不模仿其中任何一个。
2. `scripts/feedback_cycle.py` 用成对共享噪声和时间训练 600 步。损失为优胜片段流匹配、实测运动效果回归、相对冻结母模型的成对排序及输出漂移正则。只将运动维度用于成对排序。优胜与失败片段共享同一个效果目标。权重和配对行号在 updated 下。
3. 5 个独立于本轮生成器更新的家族，25 个初态，每个执行平移、举起、转向与两档质量。每任务依次为示范先验、更新前、更新后各 8 个片段和更新前选择的重复执行。先冻结选择文件的校验值，再执行全部 3750 次评测。结果在 test/report.json、test/choices.csv。没有证明这些家族对历史执行器也未见。
4. `scripts/execute_3bc.sh` 只向仿真发送每任务的一个预选片段。将第三个参数换成新目录，第二个参数换成外部输入，去掉 CHECK_CHOICE 即可独立执行。输入字段见 `scripts/generate.py` 的 INPUTS，四元数顺序 wxyz。无需输入动作编号、未来轨迹或成功标签。复现时校验命令逐项一致，物理结果允许有差异。
5. 按区域命中要求提示前 0.2 秒至后 0.4 秒内双手各有受力点超过 1 N、距请求点不超过 8 cm，连续 3 步。联合要求之后达到位姿。严格联合还要求首次双手受力后 5 步内进入目标区域、此前桌子位移不超过 5 cm、手指方向与几何达标且无跌倒。末段保持要求终止前连续 25 步满足位姿，不保证始终夹持。双手指标不等于单手对夹。

视频按实测轨迹重绘。标称质量 75 条完整录制，重载仅汇总数值。已有影片在本机 `films/feedback26.html` 和服务器 `outputs/films/feedback26.html`。本机可用 `python3 scripts/feedback_page.py` 重建页面，需要 films 下的视频和 JSON 时码，以及 evidence 下的评估文件。
