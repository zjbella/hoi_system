# 手部条件生成与优化试验

在 rp-5090 的 `~/zhangjin/genrl` 下使用现有 flow matching EMA。训练集按示范家族划分，165 条训练、45 条留出，每个留出起点分别给定原请求与另一条示范的请求。这个划分仅对本次适配有效，不能保证基础生成器预训练时也没见过。全部实验用 smalltable。

1. 对 10 帧 130 维片段，冻结原模型并训练小型残差网络。随机掩码约束物体状态、身体的一部分关节与手部条件，训练 600 次。推理使用首帧、物体几何、物体静止条件和指定手部区域。所有生成基线都固定物体，原模型不使用手部条件。
2. D-Flow 试验通过 12 节点 Euler 积分反向传播，优化起始噪声 25 次，用可微 G1 正向运动学计算手部目标误差。额外的 clearance 版本对生成帧投影关节限位、计算桌子部件的包围盒距离。
3. project_contact.py 再固定首帧及腿部、根姿态，联合修正余下九帧的腰、手臂和手指。生成阶段已经提供全身自由度。这一步只作局部几何修正。
4. 几何筛查要求指定的每只手至少一个测点距区域中心不超过 8 cm。用每帧前臂和腕到指节线段上的采样点，检测是否进入桌面和四条桌腿的包围盒超过 3 mm。该近似不能保证无穿透、平衡或接触力。物理回放另行统计。

## 复现实验

在新输出目录中运行，避免覆盖原实验。默认目录对应此次记录。脚本依赖现有权重、资产、生成库及相邻的 hoi_hand 与 hoi_loop 工作树。

```bash
cd ~/zhangjin
source env.sh
export PYTHONPATH="$BASE/genrl/src:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=7
cd genrl
python scripts/masked_hand_flow.py --output outputs/hand_partial
python scripts/masked_hand_flow.py --output outputs/hand_clearance --clearance
python scripts/project_contact.py
python scripts/limits_check.py
python scripts/audit_penetration.py
```

## 冻结执行器的对照

物理对照使用旧 Student2 i3t96gfw 和 hoi_loop 的手部注入接口。只将生成的手部请求传入原有执行器。生成的整个人体轨迹不直接写入物理仿真。两次测试中每次 45 个场景乘 7 个条件，包括一个原生请求和两类请求的三种算法。原始监控记录与新版长程策略分开。

```bash
cd ~/zhangjin/hoi_loop
export LOOP_GPU=4
source scripts/loop_env.sh
export LOOP_MODE=paired LOOP_EVAL=1 LOOP_SPLIT=test ENVS=315
# 先确认使用新的结果目录，已有 feedback 日志不能混用
for group in hand_flow_test projected_flow_test; do
  args=()
  if [[ $group == projected_flow_test ]]; then args=(--projected); fi
  export LOOP_POOL="$PWD/outputs/$group/pool.npz" RUN_DIR="$PWD/outputs/$group/test"
  test ! -e "$RUN_DIR/feedback/episodes-0.jsonl" || exit 1
  python scripts/evaluate_hand_flow.py build "${args[@]}"
  bash scripts/loop_ppo.sh "$BASE/snapshots/student2_i3t96gfw.pt"
  python scripts/evaluate_hand_flow.py report "${args[@]}"
done
```

参考 [CondMDI](https://arxiv.org/abs/2405.11126) 的局部条件和 [D-Flow](https://proceedings.mlr.press/v235/ben-hamu24a.html) 的噪声优化思路。当前实验验证的是给定手部目标后的条件生成，未验证仅凭最终搬运目标自动选取接触区域。

## 关闭部分条件网络的配对对照

在与生成实验相同的环境下执行。为保持随机数调用顺序完全相同，程序仍会训练残差网络并记录未优化的样本，优化起始噪声时只运行原始冻结网络。比较脚本要求两组使用同一目标、起点和未优化控制样本。

```bash
cd ~/zhangjin/genrl
python scripts/masked_hand_flow.py --output outputs/base_raw --base-guidance
python scripts/masked_hand_flow.py --output outputs/base_clean --clearance --base-guidance
python scripts/project_contact.py --source base_clean --target base_projected
python scripts/audit_penetration.py base_raw base_clean base_projected
python scripts/compare_adapters.py
```
