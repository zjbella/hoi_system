# Distilling the WEAVE tracking policy

Run in `~/zhangjin/hoi_system` on rp-5090. The scripts use the existing
`smalltable_rollout.npz` archive and its matching rollout4 inputs. Nothing in
the Teacher requires a mode bank. Each training stage uses 4 × 4096 environments
by default. A stage refuses to overwrite an existing training run.

| Stage | Algo and task | Policy learning | Default updates |
|---|---|---|---:|
| Teacher | hoi.ppo_distill, G1HoiObjNew | Flat tracking with the original symmetric PPO update | 1600 |
| Student1 | hoi.ppo_distill_stu, G1HoiObj | DAgger and GRU, native requests | 600 |
| Student2 | hoi.ppo_distill_stu2, G1HoiObj | Student PPO plus masked distillation, 45% donor sampling where available | 2000 |
| Student3A | hoi.ppo_distill_stu2, G1HoiObjStudent3A | Goal and contact PPO with lower-body SMP, 45% donor sampling where available | 1800 |

## Training commands

Run these in order, in tmux. The active distill28 session already runs teacher
and queues review when training succeeds. Run the student lines only after
inspecting the Teacher. For an independent experiment set a new TAG once.

```bash
cd ~/zhangjin/hoi_system
export TAG=distill28
bash scripts/distill28.sh teacher
bash scripts/distill28.sh review
bash scripts/distill28.sh student1
bash scripts/distill28.sh student2
bash scripts/distill28.sh student3
```

The stage can take a specific parent as its second argument. Default parents are
`outputs/$TAG/<previous stage>/final.pt`. Review writes the native full-start
Isaac tapes and thumb audits under `outputs/eval/${TAG}_final`. The three-frame
contact metric describes a short establishment window. Always inspect the replay
for persistent load and motion.

## Transfer contract

The Teacher shares the actual symaug implementation through composition. The
distillation config selects the training stage and saves the resolved input order.
All four teacher groups are jointly normalized. Its first linear layer has
1271 inputs in the order goal (36), future (504), extero (186), policy (545).
The first two groups encode future object and humanoid targets at offsets 1, 2, 4, 8.
The task configuration owns the rewards.

At transfer, the frozen per-channel statistics are split in this exact order.
The student copies the actor and critic strictly. It also saves a frozen actor
for the action targets after student PPO begins. State features remain unchanged.
The GRU observes current policy and extero, longterm (including target root
pose in this task), and the 9-D hand request. It estimates the 540 normalized
reference channels. The student can run with future and goal groups absent.
During training these groups supply explicit teacher targets. The Student1 loss
is normalized future MSE plus 0.1 times action-mean MSE. Student2 can adapt
a zero-initialized linear residual from longterm and mode along with the actor.
Conflicting demonstrations are downweighted using the existing supervision mask.
Student3A disables distillation and freezes the recurrent predictor. Rollout
resets and terminal targets still come from the archive.

## Verification

```bash
source scripts/env.sh
CUDA_VISIBLE_DEVICES='' python tests/flat_distill_test.py outputs/distill28/teacher/final.pt
CUDA_VISIBLE_DEVICES='' python tests/verify_flat_chain.py outputs/link28c
```

The first command checks numerical parity for teacher actions and values,
reference-free student inference, and optimizer steps on synthetic observations.
The second checks real transfer artifacts. The short link28c run uses 32
environments, two updates per student and the new Teacher's first saved
checkpoint. It tests data flow only. Never use those student weights as
performance evidence or to initialize production training.
