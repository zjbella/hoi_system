#!/bin/bash
# Usage: CARDS=4,5,6,7 NENV=4096 bash scripts/stages.sh v2
set -eo pipefail
source "$(dirname "$0")/env.sh"
export GPU_IDS=${CARDS:-4,5,6,7}
export FIDELITY_STEPS=1
unset EVENT_EVAL LOOP_EVAL FIDELITY LEGACY245 TEACHER_SAMPLER
root="$PWD/outputs/${1:?unique run name}"
mkdir -p "$root"
exec 9>"$root/stages.lock"
flock -n 9
ranks=$(awk -F, '{print NF}' <<<"$GPU_IDS")
N=${NENV:-4096}
prev=
for stage in teacher student1 student2 student3; do
  export RUN_DIR="$root/$stage" AA_RUN_STATE_DIR="$root/$stage/completion"
  mkdir -p "$AA_RUN_STATE_DIR"
  if [[ -s "$RUN_DIR/final.pt" ]];then
    prev=$RUN_DIR/final.pt
    if [[ ${STOP_AFTER:-} == "$stage" ]];then break;fi
    continue
  fi
  export TASK_NAME=${TRACK_TASK:-G1HoiObjTrackV2} CROSS_MODE_PROBABILITY=0
  cmd=(bash scripts/train_minimal_stage.sh "$stage")
  args=("+task.observation.mode.hand_request.command_dim=${PROGRAM_DIM:-195}" algo.tracking_prior=true algo.gru_reads_mode=true 'algo.condition_keys=[longterm,mode]'
     '~task.observation.extero.object_goal_progress' '~task.observation.extero.target_pos_b'
     '~task.observation.extero.target_rot_b' task.num_envs="$N" eval=false wandb.mode=offline
     checkpoint_interval=50 upload_interval=200 ++task.sim.physx.gpu_max_rigid_patch_count=524288)
  if [[ $ranks == 1 ]];then args+=(algo.use_ddp=false);fi
  if [[ -n $prev ]];then cmd+=("$prev");fi
  case $stage in
    teacher) frames=1000000000;args+=(algo.teacher_symmetry_coef="${TEACHER_SYM_L2:-0.05}" algo.digit_posture_coef="${POSTURE_COEF:-${DIGIT_COEF:-0}}" algo.posture_scope="${POSTURE_SCOPE:-digits}" task.command.rsi="${CONTACT_RSI:-false}");;
    student1) frames=300000000;args+=(task.observation.mode.hand_request.tracking_only=true);;
    student2) frames=600000000;export CROSS_MODE_PROBABILITY=.45
      args+=(task.observation.mode.hand_request.tracking_only=false task.reward.object.hand_execution.weight=2.0);;
    student3) frames=900000000;export CROSS_MODE_PROBABILITY=.60
      args+=(task=G1HoiObjTransport task.observation.mode.hand_request.goal_damping="${GOAL_DAMPING:-true}" algo.goal_only_ppo=true '~task.termination.goal_success');;
  esac
  if [[ ${ALIGNED_NATIVE:-0} == 1 ]]; then
    args+=(+task.command.reference_reset=true '~task.randomization' +task.randomization={})
    if [[ $stage == teacher ]]; then
      args+=(+task.observation.mode.hand_request.native_only=true)
    elif [[ $stage == student3 ]]; then
      # Preserve the reference task distribution and the hand clock across stages.
      # No reference reward, support perturbation, loading experiment or replay.
      args+=(task.observation.mode.hand_request.transport=false
             task.observation.mode.hand_request.effects_curriculum=false)
    fi
  fi
  if [[ -n ${HOI_ROLLOUT_DIR:-} ]]; then
    test -s "$HOI_ROLLOUT_DIR/bank.npz"
    test -s "$HOI_ROLLOUT_DIR/reference_pairs.npz"
    args+=("task.command.motion_path=$HOI_ARCHIVE"
           "task.observation.mode.hand_request.bank_path=$HOI_ROLLOUT_DIR/bank.npz"
           "task.observation.mode.hand_request.pair_path=$HOI_ROLLOUT_DIR/reference_pairs.npz"
           "algo.num_minibatches=$((4*ranks))")
    if (( ranks > 1 ));then args+=(algo.use_ddp=true); fi
    if [[ $stage == student3 ]];then
      test -s "$HOI_ROLLOUT_DIR/body.pt"
      args+=("task.reward.regularization.interaction_smp.path=$HOI_ROLLOUT_DIR/body.pt")
    fi
  elif [[ $stage == student3 && ! -s outputs/body.pt ]];then python scripts/fit_body_score.py;fi
  case $stage in
    teacher) frames=${TEACHER_FRAMES:-$frames};;
    student1) frames=${S1_FRAMES:-$frames};;
    student2) frames=${S2_FRAMES:-$frames};;
    student3) frames=${S3_FRAMES:-$frames};;
  esac
  frames=${FRAMES:-$frames}
  if [[ $stage != student3 ]];then
    if [[ ${HOI_PHYSICS:-legacy} == weave ]];then
      args+=(task.reward.object.object_position_error_exp.weight=2.0 task.reward.object.object_position_error_exp.std=0.2
             task.reward.object.object_orientation_error_exp.weight=2.0 task.reward.object.object_orientation_error_exp.std=0.35)
    fi
    args+=('~task.reward.object.generated_state_tracking' '~task.reward.object.contact_reward'
           '~task.reward.object.motion_hand_obj_relative_pos_error_exp' '~task.reward.object.goal_success_bonus')
  else
    if [[ ${TRAIN_REPLAY:-off} != off && ! -s $TRAIN_REPLAY/feedback.npz ]];then
      if [[ ${FRESH_FEEDBACK:-0} == 1 ]];then
        echo "Calibrating the Student2 checkpoint before transport PPO."
      else
        echo "No accepted physical requests collected yet. Training on the non-replay mixture."
      fi
      export TRAIN_REPLAY=off
    fi
    args+=('~task.reward.goal.goal_success_bonus' '~task.reward.goal.goal_root_position_error_exp'
           '~task.reward.goal.goal_root_orientation_error_exp' '~task.reward.regularization.smp_guidance_reward')
  fi
  export FIDELITY_STEPS=$((frames/(N*ranks)))
  git rev-parse HEAD > "$RUN_DIR/code_revision.txt"
  echo "$(date -Is) $stage global frames=$frames per rank=$N"
  "${cmd[@]}" "${args[@]}" total_frames="$frames" exp_name="program_${stage}" >"$RUN_DIR/run.log" 2>&1
  if [[ ${HOI_CONFIG_ONLY:-0} == 1 ]]; then
    prev="$RUN_DIR/final.pt"
    continue
  fi
  ck=$(python -c 'import yaml,sys;print(yaml.safe_load(open(sys.argv[1]))["run_dir"]+"/checkpoint_final.pt")' "$AA_RUN_STATE_DIR/run_state.yaml")
  test -s "$ck"
  ln -sfn "$ck" "$RUN_DIR/final.pt"
  prev=$RUN_DIR/final.pt
  if [[ ${STOP_AFTER:-} == "$stage" ]];then break;fi
done
