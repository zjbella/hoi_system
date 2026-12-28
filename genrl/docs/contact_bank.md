# 保持 A 的站位，按 B 的请求生成预接触动作

本实验验证在小桌旁给定手和接触区域时，能不能为当前站位重新生成合理的接近动作。生成器尚未从终局搬运目标自主选择接触方案。视频来自 MuJoCo 运动学回放，执行结果要单独看 Isaac 中的受力和搬运。

## 从 A 和 B 到轨迹

A 表示当前场景，提供初始状态，训练时也提供步态参考。B 是另一个示范，只提供哪只手去桌面哪个区域。B 的全身轨迹仅用于回放和对照。

1. `scripts/build_contact_bank.py::event_targets` 从重建片段最后一个真实采样时刻取手的标签。10 Hz 的十帧对应原始 50 Hz 的第 0、5、…、45 帧。不能直接用第 49 帧或第一次触碰时的指节标签。按手计算当时有接触标注的指节质心，再投影至桌子的表面采样点。生成端和执行端都从同一份物体系末帧取点，避免世界系重算和最近邻舍入导致中心不同。
2. `src/genrl/contact/flow.py::fit` 冻结原 flow 的 EMA，只训练残差网络。每条样本是 10 × 130。保留首帧，随机揭示物体状态和 4% 的后续关节位置，约半数样本揭示骨盆和下肢，每手独立丢弃 20% 的有效条件。网络读取当前噪声状态、已知值、掩码、流时间、帧时间和两手区域。最后一层从零初始化。把原模型与残差预测相加，只让未知通道贡献速度场均方误差。训练 600 次更新。这里只借鉴部分条件思想。
3. `generate` 每一步都把已知通道写回。固定预接触桌子位姿，保留首帧物体速度，随后置零。stance 组固定 A 的骨盆序列和下肢，free 组只给 A 的首帧及相同的物体约束。限位仍会略微截断腿关节。每个 A 的两种请求共用初始噪声。由于原参考里的桌子略有运动，固定桌子和固定 A 世界系骨盆并不会让物体系误差严格为零。
4. D-Flow 式优化对初始噪声求导，网络权重不动。使用 12 档采样设置以控制显存，25 次 Adam 更新，逐样本保留损失最低的结果。代价考虑指定手的平均和最坏误差、前臂及手的避碰、非指定手的间距、关节限位、二阶差分和噪声改变量。它不使用执行成功标签。
5. `src/genrl/contact/geometry.py` 依据 G1 的 MJCF 关节树做可微正向运动学。物体系点为 R_obj 转置乘以世界点与物体位置之差。用桌面与桌腿各自的包围盒近似障碍物。`correct_pose` 以 80 次优化尝试局部修正腰、臂、手指，关节增量限制在约 ±0.45 rad，保持首帧。它保留原速度通道，修正位姿后速度可能不一致。
6. `src/genrl/contact/bank.py` 核对分片顺序、配对、动作文件和重建文件摘要。只输出通过检查且不属于留出场景的 244 条轨迹，其中 137 条同源、107 条跨示范。每条路径只保存十帧、每手六个测点的均值，外加索引、时刻和区域。镜像后执行器加载 488 条。生成的全身轨迹不进 actor。
7. `scripts/eval_contact_bank.py` 在 CPU 重算几何检查，与生成时 GPU 评分对照。输出 metrics.json 和 cases.json。加 --render 使用 MuJoCo 的 mj_forward，按关节名映射，旋转用 SVD，10 Hz 线性插值到 50 Hz。视频按 20 fps 播放，末帧停留 0.9 秒。圆圈表示目标区域中心的投影，即使被遮挡也显示。俯视视频的三列共用同一相机。

## 同一个 A 的公平对照

共 42 个动作家族，每家族五个变体。按家族名排序每五个留出一个，适配器训练 165 条，评估 45 条。B 与 A 家族不同，按肩部距离预筛。原动作不能单靠重放标注满足另一个请求，反向也一样。45 组中 12 组换手集合，33 组只换区域。一次随机种子、同一个物体，开发期间反复查看过留出集。基础 EMA 可能见过这些动作。它不能证明新物体泛化。

每只指定手的误差是离目标中心最近的一个测点的距离，双手取较大值。末帧误差不超过 8 cm 算到位。几何通过还要求十帧中手和前臂采样点进入桌子包围盒的深度不超过 3 mm，末帧未指定手的测点离桌子至少 15 mm。这只检查采样点，不能证明整体无碰撞、站稳或有力接触。对重建真实接触，近似包围盒和阈值也可能误拒。

|跨示范 B 请求，45 组|到位|几何通过|误差中位数 cm|关节二阶差分均值 rad|
|---|---:|---:|---:|---:|
|保留 A 原动作|3|0|18.73|0.044|
|A 原动作直接做上身修正|39|33|3.35|0.047|
|固定 A 站位，仅加部分条件|2|1|24.37|0.155|
|部分条件加噪声优化|27|7|6.22|0.155|
|部分条件加上身修正，跳过噪声优化|38|30|2.83|0.156|
|部分条件、噪声优化、上身修正|43|32|1.77|0.155|
|不固定后续站位，其他步骤相同|45|31|1.13|0.195|

固定站位完整方案的同源请求到位 45/45，几何通过 38/45。跨示范直接拿 B 的末帧，骨盆相对 A 在桌子坐标系内的水平位置和朝向偏差中位数分别为 36.99 cm 和 35.55°。只固定起点得到 13.97 cm 和 14.89°，保留 A 站位后为 0.30 cm 和 0.12°。固定 A 时腿部最大偏差约 0.017 rad，来自限位。

噪声优化降低了末帧误差，但在相同上身修正下新增通过 7 例、丢失 5 例。直接修正原动作能通过 33 例，且更平滑，但需要原动作的未来上身轨迹。生成方案的关节位置与速度一致性残差为 1.07 rad/s，A 原动作为 0.30 rad/s。不能据此宣称生成方案全面优于局部修正。建议把直接修正 A 作为后续执行器的对照，比较配对联合成功和抖动。

## 执行器如何使用新 bank

rp-5090 的 ~/zhangjin/hoi_bank，提交 9a9c458。保留 A 的原始重建作为索引、时钟和区域标注。新 guides.npz 只在训练时提供弱引导，避免把生成的抖动变成全身逐帧监督。actor 收九维 mode，每手一个启用位和三维物体系中心，最后一维是到接触时刻的秒数。GRU 只接收 policy、extero、longterm。mode 经独立编码器进入 actor。开关为 algo.gru_reads_mode，改动会改变 GRU 的输入维度，比较时需要从对应结构重新训练。

- Teacher 使用 G1HoiObj，同源请求、完整特权信息、跟踪与目标奖励。训练模式编码器。
- Student1 使用 G1HoiObj，交替采样 Teacher 和 Student 轨迹，只训练 GRU。跨示范时提前平滑减小与 A 冲突的蒸馏权重。冻结的 actor 仍读取 mode。
- Student2 使用 G1HoiObj，PPO 更新 actor、critic 和模式编码器，继续蒸馏 GRU。跨示范时减弱 A 相关跟踪奖励和终止约束，保留平衡、步态和目标约束。
- Student3A 使用 G1HoiObjStudent3A 和 hoi.ppo_distill_stu2，继续蒸馏和目标 PPO。三个学生都显式设 45% 跨示范。对有合格跨示范轨迹的场景，在跨示范采样中以 65% 概率优先选它，其他请求从可区分候选中选取。没有引导时仍有区域与真实接触监督。

接触前 45 步开始将生成手部路径插值到 50 Hz。前 15 步渐入，最后 10 步渐出，系数上限 0.35，距离尺度 12 cm，在 hand_execution 内与其他项相加。配对评估关闭路径奖励。Student1 没有 PPO，不直接由这项奖励更新。

Student2 与 Student3A 完成后统一用 Student3A 评估环境做 210 组 A、重复 A、B。每组起点和终局目标相同。留出 45 个精确 A/B 配对不用于训练，这些 A 仍可在其他请求下参与执行器训练。时间窗为事件前 10 步到后 20 步。每个指定手必须有同一测点同时在 8 cm 内且桌子接触力大于 1 N，非指定手不得碰桌，连续满足 3 步，允许逐步更换测点。此后或同一步物体位置误差不超过 15 cm、姿态误差不超过 0.4 rad 并且没有跌倒终止，记 joint。exclusive_joint 另要求没完成另一请求。strict_both 要求 A 和 B 各自独占成功。不检查到达后保持。两次更新的短跑仅验证保存、载入、参数更新与评估通路。

## 复现

下例使用与本次相同的 G1、smalltable、原始重建 bank 和 EMA。输出写入新目录。运行脚本前确保相邻执行器工作树中的 data 和 outputs/generated_motion_novel_reconstruct.npz 可用。执行器的 scripts/audit_events.py 会生成 outputs/audit_donors.npy。四路采样用不同 GPU，需自行选择空闲设备。已有本次完整分片时可直接使用 outputs/event_bank 跳过训练与采样。

```bash
cd ~/zhangjin
source env.sh
export PYTHONPATH="$BASE/genrl/src:$PYTHONPATH"
hoi="$BASE/hoi_bank"
cd "$hoi"
python scripts/audit_events.py
cd "$BASE/genrl"
ckpt=outputs/flow_matching-unet-geom/2026-10-19_11-45-33/checkpoints/last.pt
out=outputs/event_bank_repeat
args=(--hoi "$hoi" --checkpoint "$ckpt" --out "$out")
CUDA_VISIBLE_DEVICES=4 python scripts/build_contact_bank.py train "${args[@]}"
for mode in stance free; do
  opts=(--batch 40)
  if [[ $mode == free ]]; then opts=(--batch 24 --free); fi
  for rank in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$((4+rank)) python scripts/build_contact_bank.py sample \
      "${args[@]}" --world 4 --rank "$rank" "${opts[@]}" &
  done
  wait
done
python scripts/eval_contact_bank.py --hoi "$hoi" --out "$out" --ablate
python -m unittest discover -s tests -p test_contact_bank.py
```

视频合成需要 MuJoCo EGL、Pillow、Noto Sans CJK 和带 libx264 的 FFmpeg。运行时可用 --fonts 传入字体目录。两种视角的原始缓存约占 4.1 GiB。选取每个留出动作家族的首个变体，含未通过的样本。为了先展示双手案例，把第 50 号场景放在最前。

```bash
hosts=(50 0 25 75 100 125 150 175 200)
for view in front top; do
  opt=()
  if [[ $view == top ]]; then opt=(--top); fi
  MUJOCO_GL=egl python scripts/eval_contact_bank.py --hoi "$hoi" --out "$out" \
    --ablate --render "${opt[@]}" --hosts "${hosts[@]}"
  python scripts/render_contact_video.py --out "$out" "${opt[@]}" --hosts "${hosts[@]}"
done
```

执行器运行前将生成的 guides.npz 放到相应工作树 outputs/ 下。现有实验的文件已经就位。不要在训练中替换。以下第二条命令用于新实验，当前训练已经启动，可直接执行第三条。

```bash
cd ~/zhangjin/hoi_bank
tmux new-session -d -s hoi_bank4 'cd ~/zhangjin/hoi_bank && CARDS=0,1,2,3 ENVS=4096 CROSS=0.45 PAIR_EVAL=1 bash scripts/run_hand.sh bank45'
python3 scripts/hand_status.py outputs/bank45
```

每卡 4096 个环境，四卡共 16384 个，每次采集 32 步。四阶段预算依次为 10 亿、3 亿、10 亿、3 亿帧。训练日志在 outputs/bank45/pipeline.log，权重为各阶段目录的 final.pt，评估为 student2 和 student3 下的 paired/summary.json。离线记录，不依赖在线面板。
