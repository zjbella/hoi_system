# WEAVE 小桌物理回放训练

工作目录为 rp-5090 上的 `~/zhangjin/hoi_system`，统一入口为 `scripts/rollout4.sh`。唯一动作数据源为 `../weave24/newrl/data/weave/smalltable_rollout.npz`，旁边的 meta.yaml 给出关节顺序。每组四卡，每卡 8192 个环境，每轮采集 32 步，共 1,048,576 个全局样本。PPO 每轮 4 个 epoch，每个 epoch 16 个 minibatch，单个全局 minibatch 有 65,536 个样本。两组独立从头训练。

| tmux | GPU | 阶段 | 迭代数 | 训练内容 |
|---|---|---|---:|---|
| roll4_sym | 0–3 | ppo_symaug | 800 | G1HoiObjNew 全长示范跟踪，提前失败时终止。无终点目标和接触命令 |
| roll4_distill | 4–7 | Teacher | 800 | G1HoiObjTrackNative 同源跟踪，参考手指、受力面监督，遮蔽终点与接触命令 |
| 同上 | 4–7 | Student1 | 150 | 同源 GRU 蒸馏，actor 移除参考未来观测 |
| 同上 | 4–7 | Student2 | 400 | GRU、PPO 和跟踪奖励，跨示范概率逐渐升至 45% |
| 同上 | 4–7 | Student3 | 400 | G1HoiObjTransport 继承 Student3A，沿用学生第二阶段算法，目标 PPO、接触和全身风格奖励，跨示范概率逐渐升至 60% |

四卡训练相对上一版单卡保持全局样本预算和 minibatch 大小。策略收集新经验的轮次减少了，训练动力学仍可能不同。学生使用共享模块，分布式梯度由 ppo_distill 显式 all-reduce。

## 数据和重放

- 按去除 __policy_rollout 和变体后缀后的家族名划分。209 条来自 42 个家族，119 条训练、45 条验证、45 条测试。保留缺少一个变体的家族，不按行号整除 5。
- bank 直接截取实际 rollout 10 个关键帧，相邻间隔 5 个物理控制步。先找首次接触，再在其后找连续 3 帧接触相同表面邻域的时刻，优先考虑双手较快同时到达、指节较多且时间较早的动作。bank 仅保存真实轨迹的片段。没有使用旧生成器拟合的运动。
- 两种 Teacher 各自保留原训练时域，纯 PPO 用序列末，蒸馏组从接触提示至少 20 步之后、物体移动大于 20 cm 且有接触的帧采样。固定回放按同一条 rollout 取上述候选的中位帧。
- 配对时在桌子坐标系四种旋转下对齐身体。训练只用不同训练家族、相同用手数量的候选。119 条训练动作中 104 条有跨示范候选，共 749 对。另 15 条始终同源，故实际跨示范比例低于配置上限。风格分数模型仅用训练家族重新拟合。
- 139 个双手任务各执行 A、B、重复 A，验证和测试各 30 个起点。B 取另一示范，A 和重复 A 的命令相同。检查相同初态、质量、材料、目标和时限。命中不代表持续对夹。用各自的测试分组报告结果。

## 操作

仅全新运行时建立输入。当前已生成，脚本会拒绝原地重建 bank。旧实验保留在其他目录，本次没有继续使用历史权重。

```bash
cd ~/zhangjin/hoi_system
bash scripts/rollout4.sh prepare
bash scripts/rollout4.sh configs
tmux new-session -d -s roll4_sym 'bash scripts/rollout4.sh sym >outputs/rollout4/sym.log 2>&1'
tmux new-session -d -s roll4_distill 'bash scripts/rollout4.sh distill >outputs/rollout4/chain.log 2>&1'
```

训练状态和输入审计可用下面的命令检查。审计优先读取实际 Hydra 配置，等待中的学生阶段读取 configs 生成的配置。

```bash
cd ~/zhangjin/hoi_system
source scripts/env.sh
python tests/rollout4_audit.py
tail -n 5 outputs/rollout4/sym.log
tail -n 5 outputs/rollout4/chain/teacher/run.log
```

两组结束后可分别用 `bash scripts/rollout4.sh review_sym` 与 `bash scripts/rollout4.sh review_distill` 进行回放。固定评估使用单卡，按真实回合时长记录。训练目录在 outputs/rollout4，回放数据写入 outputs/eval/rollout4_sym 与 outputs/eval/rollout4_distill，影片写入 outputs/films。
