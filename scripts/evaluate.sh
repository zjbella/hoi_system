#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
d=$(realpath "${1:?pool directory}")
mode=${2:-wrist}
export LOOP_EVAL="$d/pool.npz" LOOP_RESULT="$d/$mode.npz" RUN_DIR="$d/hydra_$mode"
args=(+task.observation.mode.hand_request.arm_points=true +task.observation.mode.hand_request.track_points=true)
case "$mode" in
wrist) ckpt=../hoi_bank/outputs/extend_bc_wrist/final.pt;;
surface) ckpt=../hoi_bank/outputs/fidelity/Surface15/final.pt
args+=(+task.observation.mode.hand_request.wrist_only=true +task.observation.mode.hand_request.surface_mode=reward);;
program)
 ckpt=${POLICY:?set POLICY to a Student3 Transport checkpoint}
 args=("+task.observation.mode.hand_request.command_dim=${PROGRAM_DIM:-195}" task=G1HoiObjTransport algo.tracking_prior=true algo.gru_reads_mode=true 'algo.condition_keys=[longterm,mode]'
       algo.goal_only_ppo=true '~task.observation.extero.object_goal_progress' '~task.observation.extero.target_pos_b'
       '~task.observation.extero.target_rot_b' '~task.termination.goal_success');;
*) echo "Unknown actor"; exit 1;;
esac
N=$(python -c 'import numpy as n,os; print(len(n.load(os.environ["LOOP_EVAL"])["host"]))')
bash scripts/train_minimal_stage.sh student3 "$(realpath "$ckpt")" task.num_envs="$N" algo.use_ddp=false wandb.mode=offline eval=false "${args[@]}"
test -s "$LOOP_RESULT"
