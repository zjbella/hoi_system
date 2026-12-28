# G1 怎样选一双手的接触，再把小桌搬到目标

**当前训练和闭环入口见 [WORKSPACE.md](WORKSPACE.md)。** 在项目根目录执行 `./hoi check`。下文保留早期实验配方，当前四阶段配方使用 `scripts/distill28.sh`。

**问题。** 同一目标有多个可行抓法，同一个抓法也可能既能推又能举。给定真实初态、物体质量和目标物体位姿，预测在当前控制器下每个短片段会带来怎样的物体运动，只执行一个。评估时分开检查接触、部分完成、精确到达和放稳。

**实验范围。** 一种 WEAVE 小桌，Isaac Lab 刚体仿真，双手为闭环主实验。单手用来诊断 Teacher。桌板接触可以是正确动作，不设禁止接触上表面的奖励。质量变化包含同比例惯量变化。未检验不同网格、障碍物或真实机器人。生成和打分基于已测策略的能力，不能把一次失败解释成物理不可行。

- [评测协议](PROTOCOL.md)给出了预先确定的分组、主要对照、容差和失败定义。指标和训练奖励有意分开。
- [实验记录](JOURNAL.md)含时间、工程修复和早期结果。[论文思路和实验分析](PAPER.md)与[旧执行器闭环预实验](tables/pilot.md)单独列出历史试验，避免与新版混读。[第一轮方案](LEGACY.md)和[历史结果](RESULTS.md)只供复现旧模型。
- 工作站为 rp-5090 的 `/home/btx0424/zhangjin/hoi_system`，本地镜像为 `/home/zhangjin/storage/object_hoi/outputs/hoi_system`。下文命令从服务器项目根目录运行。目录内有独立 Git 历史，权重与素材不进 Git。

## 一条主线

| 步骤 | 输入 | 输出及实现 |
|---|---|---|
| 物理与运动先验 | 42 个示范家族，各 5 个变体，逐家族划分。小桌密度 200，标称质量 1.2665 kg | `scripts/setup.sh` 链接已有数据、接触段、模型。`src/hoi1/mass_profile.py` 及物体构建器校验质量、惯量。训练集的运动先验用于训练控制器和提供第一轮候选 |
| 控制器预训练 | 全身、手指、物体的示范与物理状态 | Teacher 看未来。Student1 从当前本体和桌子、起终点、手部命令恢复隐变量。Student2 做混合示范 PPO。全过程见 `scripts/stages.sh` |
| 冻结 Student2 并采集 | 102 个可配对起点，每个起点固定 8 个请求，分别改变 3 种目标和 3 个质量。另有同源 A、跨示范 B、先验和重复 A 对照 | `scripts/calibrate.sh` 逐个物理执行，记录第一次受力、接触位置、位姿、载荷和失败。新策略用新的反馈文件夹，强制核对权重摘要。这里的“冻结”指收集和生成器拟合时不改动作策略 |
| 学习候选与效果 | 当前机器人与桌子、目标、质量、接触时刻和噪声。只用训练家族的合格请求学习流模型，正负例都训练选择器 | `scripts/effect_flow.py` 输出 13 帧 × 71 维建议和一个 8 维效果。`scripts/outcomes.py` 预测事件、0.3/0.6/1.0 秒后的实际运动分布摘要。`scripts/fresh.py` 用第一轮新候选再采 2,928 条训练回合 |
| 训练 Student3 | 重采样通过筛查的请求、独立采样任务、跨示范与同源任务 | `scripts/accept.py` 只回放命令与起终点，不重放旧动作。Student3 的动作和 PPO 数据始终由当前策略生成 |
| 最终物理闭环 | 冻结训练好的 Student3，重新从第一轮采集开始 | `scripts/measure.sh` 重训提议和选择器，`scripts/refit.sh` 把新一批真实结果加到第二轮。`scripts/trial.py` 先锁定决定再仿真，`scripts/play_task.sh` 只执行一个候选。离线评估执行所有候选用于上限和误差分析 |

### 为什么用 33 维

两手各 1 个启用位、3 个物体系接触中心坐标，加 1 个距指定时刻的秒数，共 9 维。每手再给 3 维腕相对中心位置，共 15 维。每手另加 3 个三维向量，分别是手腕到手指中心的单位方向、拇指与其余手指的均值差、最后 0.2 秒的腕位移，合计 33 维。没有肘、骨盆或足部的指定轨迹。朝向提示不能证明指腹受力。

完整片段仍保留。`src/hoi1/program.py` 根据 −0.4、−0.2、0 秒三帧检查每手 6 个指节、手腕和接近方向。区域得分使用过滤到桌子的真实接触点与力，训练还比较手形和方向。取得接触后停止发接近奖励。`src/hoi1/transport.py` 把提前就位、先碰别处再换手、提前移动桌子分开记。原始接触标签常早于标定时刻，故接触时刻是形成有用姿态的时间窗，不保证是全回合第一次碰触。

195 维对照为 15 + 2 × 3 × 30。每帧有腕、方向、6 个指节相对腕的位置和 6 个软权重。`scripts/expand_command.py` 把原 33 维输入层线性嵌入详细表示，校正归一化，先验动作相同再比较等预算微调。此对照不能判定从头训练的最优宽度。

### 生成、选择和反馈

首轮以训练家族示范提供运动支持。后续条件流在起点姿态和速度的低维基上建模，另给物体相对目标、载荷和时钟。桌子四分之一圈对齐只用于表示和候选，桌腿的实际几何仍参与物理碰撞。时间轴从标定接触前 0.9 秒到后 0.3 秒，10 Hz。每帧为 53 个关节角、根和物体各 3 位置加 6 旋转。片段是局部交互建议，第一帧不要求等于回合重置帧。

流匹配同时学习请求与实测的接触后 0.3 秒位移、旋转向量、持续举升高度和双手负载时间。最后三帧提议不当作实测效果。选择器另用失败例、组内排序和带掩码的多时刻回归来预测效果。缺失未来帧不计回归。默认流训练 AdamW 学习率 0.001、1,400 步、生成积分 32 步。选择器用三个随机种子，每个 110 轮。另用训练集成功和失败回合校准预期举升高度和双手受力时长，时长按 3 秒截断。它们与流采样出的期望效果分开保存，不参与主排序。主设置每次提 8 个，质量和穿透检查后依预测效用选 1 个。多个预测头和集成方差不等于校准后的成功概率。

## 配方与运行

环境由相邻的 `env.sh` 和 `active-adaptation` 提供，GenRL、物体资源和历史执行器已整合至本仓库工作目录。

```bash
cd ~/zhangjin/hoi_system
bash scripts/setup.sh
tmux new-session -d -s hoi_replica 'CARDS=4,5,6,7 MEASURE_CARDS=4,5,6,7 NENV=8192 bash scripts/run_paper.sh replica >outputs/replica.log 2>&1'
tail -c 200 outputs/replica/teacher/run.log
```

每卡 8,192 个环境，每个更新 32 步，四卡全局每更新 1,048,576 个仿真步。换卡数会改变全局批量。新实验请用独立标签。入口跳过已有的完成权重，部分完成的单阶段不可当成已恢复优化器状态。物理测试只复用同一权重、同一任务规范且无接触缓存错误的文件。

| 阶段 | 更新数 | 配置 |
|---|---:|---|
| Teacher | 1,600 | `G1HoiObjTrackOpposition` 和 `hoi.ppo_distill`，遮蔽目标及命令，跟踪全身、物体、腕指几何和示范中对应的拇指接触。对称损失系数 0.05 |
| Student1 | 400 | `hoi.ppo_distill_stu`。同源请求，GRU 读目标和手部命令，渐进式学生 rollout 和特征、动作学习。共享动作头与教师冻结 |
| Student2 | 1,100 | `hoi.ppo_distill_stu2`。保留运动跟踪和蒸馏。跨示范只配相同用手数，概率升至 45%。接近时降低冲突的 A 监督。`scripts/open_condition.py` 使打开独立条件编码分支的第一步保持原动作 |
| Student3 | 1,350 | `G1HoiObjTransport` 继承 `G1HoiObjStudent3A`，继续用 `hoi.ppo_distill_stu2` 的纯 PPO 路径。取消跟踪、模仿、骨盆目标、成功即终止，保留全身动作风格、手部要求、目标进度与保持。仅双手 |

Student3 在非反馈请求上按课程增加跨示范和外部目标，各自上限 60%。反馈请求上限 35%，这些比例不可直接相加。外部目标包含平移 25–58 cm、举高 18–58 cm 或随动转向 0.35–1 rad。独立任务的桌子起点每轴 ±5 cm、偏航 ±10°，其余示范目标平移扰动每轴至多 12 cm。约三分之一环境取标称质量，其余独立采 0.65–1.60 倍，同步缩放惯量。质量给生成和选择，动作策略只通过状态反馈适应。

其他可独立执行的复现实验如下。

```bash
# Student2 完成自动采样后，另外两卡做等预算的宽度、反馈和保持对照
CARDS=2,3 NENV=8192 S3_UPDATES=240 bash scripts/branches.sh physics33
# 冻结一个训练好的新版控制器，完整再采集
MEASURE_CARDS=4,5,6,7 PROGRAM_DIM=33 bash scripts/measure.sh program outputs/physics33/student3/final.pt outputs/physics33/final_loop
# 分析全部训练曲线与检查本地逻辑
source scripts/env.sh
for s in teacher student1 student2 student3; do python scripts/curve.py outputs/physics33/$s; done
for f in tests/*_test.py; do python "$f"; done
```

## 从外部状态发起一次任务

```bash
d=outputs/physics33/final_loop
CARD=4 bash scripts/play_task.sh "$d" "$d/free/input.npz" outputs/top_one
# 只想在 CPU 上生成并选择时
python scripts/generate.py "$d/free/input.npz" "$d/refreshed" outputs/prediction --k 8
```

NPZ 每个字段都带 batch 维。`joint_pos`、`joint_vel` 各 53 维，名称顺序见 `configs/links.npz`。`root_` 和 `object_` 分别后接 `pos_w`、`quat_w`、`lin_vel_w`、`ang_vel_w`。目标是 `goal_pos_w` 和 `goal_quat_w`。位置单位米，世界系四元数 wxyz，世界原点以每个环境局部为准。返回的 `predicted_response` 是生成的效果假设，`effects` 是选择器对三个时刻的物理变化预测，`expected_held_m` 和 `expected_loaded_seconds` 是经成功和失败样本校准的额外诊断。可选 `mass_kg` 为标称质量的 0.5–2 倍，`clock` 为 50 Hz 下的 45–330 步，默认 165。当前只支持双手小桌。无合格候选时 `abstain` 为真，CLI 返回 3，执行器不会自动改用某条示范。

同一已选请求另输出六档质量的预测，固定起点、时钟、抓法和目标。`load_grid_kg` 给出 0.65、0.85、1、1.3、1.6、2 倍标称质量的实际公斤数。`load_events` 形状为 [批量,6,事件数]，最后一维按 `event_names` 查 `supported_lift`、`end_supported`、`stable` 等。`load_effects` 形状为 [批量,6,3,8]，分别为 0.3、0.6 和 1.0 秒的位移、旋转向量、离地高度增量及双手受力时间占比。实测载荷仅是仿真条件。2 倍质量为外推，分数无法认证承重上限。无几何合格候选时必须同时读取 `abstain` 并拒绝执行。

生成和排序无须推理期示范。`scripts/portable.py` 只用当前传感器、本体历史、物体起终点和压缩命令调用 TorchScript，接口见 `controller/contract.json`。Isaac 验证外壳仍加载数据集来初始化模型元数据，任务注入覆盖模板状态。生成的短片段预览和真正物理回放在视频中分开标识。

## 回放与截帧

完整运行后在服务器打开 `outputs/films/index.html`，或在本地镜像打开 `films/index.html`。网页不访问网络。每部片按试验顺序保留整个回合，提前终止的分栏停在其末帧。留意运动学预览和受力记录的区别，前者无法证明可执行性。跳转链接可加 `#pilot_free_mode/14` 等片名和从 1 计数的章节号。

```bash
python scripts/review.py films --verify
python scripts/sheets.py films/pilot_free_mode 14 --times -0.2 0.6 1.5 end --out frames/check.jpg
```

回放页由 JSON 时码生成。`--verify` 用 ffprobe 核对帧数和片长。脚本以 50 Hz 仿真时钟记录，视频依渲染步长为 10、25 或 50 fps。各章节中的截图时间相对指定的接触时刻。
