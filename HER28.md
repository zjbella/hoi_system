# 双手 Effect Flow 的物理复验与目标重标

在 rp-5090 的 `~/zhangjin/hoi_system` 运行。生成器是 `scripts/effect_flow.py` 中的条件响应流。它沿用 genrl 的 G1 运动学、PointNet++ 物体特征和三轴尺寸。冻结旧的 21 维双手 3BC 执行器和效果选择器。只更新响应流网络，不改变 Actor、PPO、GRU 和原始全身 FM。

## 一条命令复现

```bash
cd ~/zhangjin/hoi_system
tmux new-session -d -s her_repeat 'CARD=7 bash scripts/her_cycle.sh outputs/her_repeat >outputs/her_repeat.log 2>&1'
```

环境由 `scripts/env.sh` 设置。训练用 CPU，三次物理采集调用 Isaac Lab。用 CARD 指定一张至少有 17 GB 可用显存的卡。新一轮需要新目录。相同命令可复用已完成的采集。单独跑 CPU 回归测试用 `source scripts/env.sh && CUDA_VISIBLE_DEVICES='' python tests/hindsight_test.py`。父权重默认为 `outputs/geom28/updated`，可通过 BASE_FLOW 指定含 response_flow.pt 和 effects.pt 的兼容目录。

## 数据流与假设

1. `her_pool.py` 校验 rollout 存档和 bank 的 SHA-256，从 smalltable_rollout.npz 提取第 0 帧状态和速度。按真实 family 字段划分，避免缺失变体造成序号错位。只用双手示范的初态，随机扰动物体平面位置与 yaw，独立采样平移、举升、转向目标及质量。每个任务采 4 条生成请求，时钟固定为 165 帧。候选数、选中序号和任务在仿真前固化。
2. `her_physics.sh` 使用冻结 Actor 复现物理执行，采全部候选的第一次 episode。时间上限 430 帧，50 Hz，关闭首次到达终止。状态第 0 帧是复位状态，受力第 i 帧对应状态第 i+1 帧。死亡和自动复位后的帧不进入重标。每组的 Actor、初始状态、目标、质量和时钟必须一致。
3. `hindsight.py` 仅处理原目标从未达成、指定双手请求已建立、几何通过且没有跌倒、倾覆或掉落的训练轨迹。物体相对初始位置移动超过 16 cm 或旋转超过 0.45 rad，排除新目标在初态就能满足容差的样本。选择最后一个合格窗口的末帧。15 帧内相对末帧漂移不超过 4.5 cm 和 0.14 rad。支持举起需桌腿最低点升高至少 8 cm，贴地搬运需高度变化小于 4 cm，两者要求至少 13 帧双手受力且末帧仍受力。松手放置要求末尾连续 15 帧双手均无有效受力且物体贴地。只产生一个候选新目标。目标为环境局部坐标下完整位置和 wxyz 朝向，通过部署用 task() 重新转入初始物体系，核对 154 维任务向量前 145 维不变。
4. `her_verify.py` 把原请求和起点配上新终点再执行。原始 goal_id 只记录来源，网络通过 task 接收新的 9 维位姿。核验相同命令、同一权重和物理配置。保留新目标下接触符合要求、连续 25 帧进入目标范围并且没有跌倒或失载的样本。举起还要求有效受力下持续抬升至少 7 cm。原始失败仍用于原始目标下的偏好比较，不能把新目标下的结果当作原目标的成功。
5. `her_fit.py` 用同一父模型、同一随机种子、同一批偏好对运行两次 600 步。偏好批量 96，HER 额外 32 条，随机流独立。原目标下的正负偏好、流匹配、父模型约束全部保留。HER 部分用新目标对应的原请求轨迹，以及第二次执行的真实 300 ms 位移、转动、受力举升高度和双手受力时长。每个原任务总采样权重相同。辅助损失权重取 0.2 与两倍有效任务数除以偏好对数的较小值。梯度只经过 Effect Flow。
6. `her_report.py` 在本轮未用的起点家族上做预先固定的配对测试。控制组与 HER 组共享生成噪声及选择器，同一起点和目标各采 4 条。额外复跑控制组选中的请求，估计物理分歧。报告 top-1、4 选 1 理论上限和按家族重采样的区间。选择器拒绝的任务保留在总分母，按现有回退策略执行。测试结果不回流训练。

## 阅读结果

- `train/wrist.npz` 记录原目标结果。完整物理轨迹保存在同目录的 `wrist.trace.npz`。
- `verify/candidate.npz` 和 `updated/hindsight.npz` 分别保存候选和复验通过的重标。rows 可追溯至原始 rollout，tick 是状态帧号。
- `control/` 为等步数无 HER 模型，`updated/` 为带 HER 的实验模型。二者都可以直接交给 generate.py。运行时不需要 hindsight 数据。
- `test/report.json` 汇总结果，`test/trials.csv` 每项任务各列出 control、her 和 repeat。`goal` 仅要求同一帧位置误差不超过 15 cm，旋转误差不超过 0.4 rad。`settled_joint` 要求首轮双手受力时先接近指定区域、接触前位移小、手形达标后到达目标且不跌倒。`hold` 再要求连续 25 帧位姿达标，`end` 要求最后 25 帧达标。手形只在建立接触时判定，保持指标衡量的是物体位姿。
- `python scripts/her_film.py outputs/her28 --verify` 导出复验前 3 条。`python scripts/her_film.py outputs/her28` 导出测试首个起点的 3 种任务。设置 HOI_ARCHIVE 和 HOI_ROLLOUT_DIR 后将导出的 npz 再传给同一脚本，可在可用的 MuJoCo 渲染环境下生成 MP4。这是物理状态重渲染。

只测试了一个物体和一个历史执行器。初始状态按本轮后训练的划分隔离，继承权重有历史训练数据，不能据此声称执行器从未见过该类动作。条件成功率依赖具体策略和质量。切换到新 9 维执行器时需重新采集反馈并匹配执行接口。

## 首轮复验记录

`outputs/her28` 上的 1,896 次训练采集共形成 309 对偏好。22 条轨迹提供了与原始目标不同的候选目标。换目标执行后，16 条曾达标，6 条同时满足严格接触与到达条件，3 条保持过 0.5 秒，其中 1 条因掉落等检查淘汰。最终 2 条通过，辅助项系数为 4/309。具体原因见 `verify/audit.csv`，一条记录可以对应多个失败原因。

用 `python scripts/her_film.py outputs/her28 --accepted` 导出本轮全部通过的样本。画面左侧是原目标，右侧为重新输入实际到达位姿后的回放。两侧使用同一个旧执行器，接触请求相同。试验 11 将抬高 39 cm 的原目标改为贴地移动，复验末帧位置误差 11.1 cm。试验 1614 从水平移动改为边搬边抬高约 35 cm，复验最近位置误差 10.9 cm，结束误差 27.0 cm。这条样本证明机器人曾保持到位 0.5 秒，不满足最后 0.5 秒到位的更严格要求。
