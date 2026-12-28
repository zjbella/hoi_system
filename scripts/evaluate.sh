#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
d=$(realpath "${1:?pool directory}")
mode=${2:-wrist}
stage=student3
export LOOP_EVAL="$d/pool.npz" LOOP_RESULT="$d/$mode.npz" RUN_DIR="$d/hydra_$mode"
args=(+task.observation.mode.hand_request.arm_points=true +task.observation.mode.hand_request.track_points=true)
case "$mode" in
palm27)
 ckpt=${POLICY:?provide the matching Palm27 checkpoint}
 export FLAT_DISTILL=1
 args=(+task.observation.mode.hand_request.palm_pose=true
       algo.flat_tracking=true algo.tracking_prior=true algo.gru_reads_mode=true algo.goal_only_ppo=true
       'algo.teacher_keys=[goal,future,extero,policy]' 'algo.privileged_in_keys=[goal,future]'
       'algo.condition_keys=[longterm,mode]' '~task.observation.extero.object_goal_progress'
       '~task.observation.extero.target_pos_b' '~task.observation.extero.target_rot_b');;
wrist) ckpt=outputs/history/bank/extend_bc_wrist/final.pt;;
surface) ckpt=outputs/history/bank/fidelity/Surface15/final.pt
args+=(+task.observation.mode.hand_request.wrist_only=true +task.observation.mode.hand_request.surface_mode=reward);;
program|student1|student2)
 ckpt=${POLICY:?set POLICY to the matching checkpoint}
 if [[ $mode != program ]];then stage=$mode; fi
 export TRAIN_REPLAY=off
 args=("+task.observation.mode.hand_request.command_dim=${PROGRAM_DIM:-195}" task=G1HoiObjTransport algo.tracking_prior=true algo.gru_reads_mode=true 'algo.condition_keys=[longterm,mode]'
       '~task.observation.extero.object_goal_progress' '~task.observation.extero.target_pos_b'
       '~task.observation.extero.target_rot_b' '~task.termination.goal_success')
 if [[ $stage == student3 ]];then args+=(algo.goal_only_ppo=true); fi;;
*) echo "Unknown actor"; exit 1;;
esac
if [[ ${ALIGNED_NATIVE:-0} == 1 ]];then
  args+=(+task.command.reference_reset=true)
  if [[ $mode == program || $mode == student1 || $mode == student2 ]];then
    args+=(task.observation.mode.hand_request.transport=false task.observation.mode.hand_request.effects_curriculum=false)
  fi
fi
if [[ -n ${HOI_ROLLOUT_DIR:-} ]];then
  args+=("task.command.motion_path=$HOI_ARCHIVE"
         "task.observation.mode.hand_request.bank_path=$HOI_ROLLOUT_DIR/bank.npz"
         "task.observation.mode.hand_request.pair_path=$HOI_ROLLOUT_DIR/reference_pairs.npz")
  # The frozen 3BC wrist runner uses Student3A with lower-body SMP.
  if [[ $mode != wrist && $mode != palm27 ]]; then
    args+=("task.reward.regularization.interaction_smp.path=$HOI_ROLLOUT_DIR/body.pt"
           '~task.reward.regularization.smp_guidance_reward')
  fi
fi
N=$(python -c 'import numpy as n,os; print(len(n.load(os.environ["LOOP_EVAL"])["host"]))')
audit="$d/${mode}_physics_errors.log"
: >"$audit"
bash scripts/train_minimal_stage.sh "$stage" "$(realpath "$ckpt")" task.num_envs="$N" algo.use_ddp=false wandb.mode=offline eval=false "${args[@]}" \
  ++task.sim.physx.gpu_max_rigid_patch_count=524288 2>&1 | \
  awk -v path="$audit" '{print;fflush(); if($0~/[Pp]hys[Xx] error:|[Bb]uffer overflow|[Dd]ropping contacts/){print >path;fflush(path)}}'
if test -s "$audit";then
  echo "Physics capacity error; invalidating this evaluation" >&2
  test ! -e "$LOOP_RESULT" || mv "$LOOP_RESULT" "$LOOP_RESULT.invalid"
  exit 2
fi
test -s "$LOOP_RESULT"
