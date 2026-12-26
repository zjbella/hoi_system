#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
export TASK_NAME=${TRACK_TASK:-G1HoiObjTrackV2}
export TEACHER_SAMPLER=$(realpath -m "${2:?output directory}")
export RUN_DIR=$TEACHER_SAMPLER/hydra
ck=$(realpath -e "${1:?teacher checkpoint}")
args=()
if [[ ${ALIGNED_NATIVE:-0} == 1 ]];then
  args+=(+task.command.reference_reset=true +task.observation.mode.hand_request.native_only=true
         '~task.reward.object.generated_state_tracking' '~task.reward.object.contact_reward'
         '~task.reward.object.motion_hand_obj_relative_pos_error_exp' '~task.reward.object.goal_success_bonus')
fi
n=210
if [[ -n ${HOI_ROLLOUT_DIR:-} ]];then
  n=$(python -c 'import json,os;print(json.load(open(os.environ["HOI_ROLLOUT_DIR"]+"/archive.json"))["clips"])')
  args+=("task.command.motion_path=$HOI_ARCHIVE"
         "task.observation.mode.hand_request.bank_path=$HOI_ROLLOUT_DIR/bank.npz"
         "task.observation.mode.hand_request.pair_path=$HOI_ROLLOUT_DIR/reference_pairs.npz")
fi
if [[ ${MOTOR_TEST:-0} == 1 ]];then n=375; fi
if [[ ${PROBE_WINDOWS:-0} == 1 ]]; then n=840; fi
bash scripts/train_minimal_stage.sh teacher "+task.observation.mode.hand_request.command_dim=${PROGRAM_DIM:-195}" checkpoint_path="$ck" task.num_envs="$n" algo.use_ddp=false \
    algo.tracking_prior=true algo.gru_reads_mode=true 'algo.condition_keys=[longterm,mode]' \
    '~task.observation.extero.object_goal_progress' '~task.observation.extero.target_pos_b' \
    '~task.observation.extero.target_rot_b' eval=false wandb.mode=offline "${args[@]}"
if [[ ${TEACHER_MIRROR_PROBE:-0} == 1 ]];then test -s "$TEACHER_SAMPLER/mirror.json";else test -s "$TEACHER_SAMPLER/report.json";fi
