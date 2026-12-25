#!/bin/bash
# Pure PPO control. Do not use its checkpoint to initialize ppo_distill.
set -eo pipefail
source "$(dirname "$0")/env.sh"
tag=${1:?unique run tag}
root=$PWD
export GPU_IDS=${CARDS:-${CARD:-0}}
ranks=$(awk -F, '{print NF}' <<<"$GPU_IDS")
export RUN_DIR=$PWD/outputs/$tag/teacher WANDB_MODE=offline
export AA_RUN_STATE_DIR=$RUN_DIR/completion
N=${NENV:-8192}
args=()
if [[ $ranks == 1 ]];then args+=(algo.use_ddp=false);fi
if [[ -z ${2:-} && -e $RUN_DIR/wandb/latest-run ]];then echo "Use a fresh tag" >&2; exit 2; fi
if [[ -n ${2:-} ]]; then
  export TEACHER_SAMPLER="$root/outputs/eval/$tag" RECORD=all
  export RUN_DIR="$TEACHER_SAMPLER/hydra"
  N=210
  args+=("checkpoint_path=$(realpath -e "$2")")
fi
mkdir -p "$RUN_DIR" "$AA_RUN_STATE_DIR"
git rev-parse HEAD >"$RUN_DIR/code_revision.txt"
cd "$AA_FRAMEWORK_ROOT"
"$AA_FRAMEWORK_ROOT/venv/isaac51/.venv/bin/python" scripts/launch_ddp.py "$GPU_IDS" "$root/scripts/train_generator_minimal.py" \
 task=G1HoiObjTrackV2 algo=ppo_symaug 'algo.in_keys=[policy,extero,goal,future]' algo.muon=True algo.entropy_coef=0.0005 \
 +task.command.physics=weave +task.objects.object.physics=weave +task.command.reference_reset=true \
 '~task.randomization' +task.randomization={} discard_unused_obs=false \
 '~task.observation.longterm' '~task.observation.supervision' '~task.observation.future.future_finger_reference' \
 '~task.observation.extero.object_goal_progress' '~task.observation.extero.target_pos_b' '~task.observation.extero.target_rot_b' \
 +task.observation.mode.hand_request.native_only=true +task.observation.mode.hand_request.command_dim=33 \
 '~task.reward.object.generated_state_tracking' '~task.reward.object.contact_reward' '~task.reward.object.reference_hand_tracking' \
 '~task.reward.object.motion_hand_obj_relative_pos_error_exp' '~task.reward.object.goal_success_bonus' \
 task.reward.object.object_position_error_exp.weight=2.0 task.reward.object.object_position_error_exp.std=0.2 \
 task.reward.object.object_orientation_error_exp.weight=2.0 task.reward.object.object_orientation_error_exp.std=0.35 \
 task.num_envs="$N" eval=false wandb.mode=offline checkpoint_interval=50 upload_interval=200 \
 ++task.sim.physx.gpu_max_rigid_patch_count=524288 total_frames="$((N*32*ranks*${TEACHER_UPDATES:-1600}))" \
 "exp_name=native_$tag" "hydra.run.dir=$RUN_DIR" "${args[@]}"
if [[ -z ${2:-} ]];then
 ck=$(python -c 'import yaml,sys;print(yaml.safe_load(open(sys.argv[1]))["run_dir"]+"/checkpoint_final.pt")' "$AA_RUN_STATE_DIR/run_state.yaml")
 test -s "$ck"
 ln -sfn "$ck" "$RUN_DIR/final.pt"
fi
