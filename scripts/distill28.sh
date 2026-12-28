#!/bin/bash
# Entry point: teacher, review, student1, student2, student3. One stage at a time.
set -eo pipefail
source "$(dirname "$0")/env.sh"
export HOI_ARCHIVE=$(realpath -e ../weave24/newrl/data/weave/smalltable_rollout.npz)
export HOI_ROLLOUT_DIR="$PWD/outputs/rollout4/inputs"
export ARCHIVE=rollout CARDS=${CARDS:-4,5,6,7} NENV=${NENV:-4096} TEACHER_UPDATES=${UPDATES:-1600}
export FLAT_DISTILL=1 HOI_PHYSICS=weave TRAIN_REPLAY=off FRESH_FEEDBACK=0
unset HOI_CONFIG_ONLY WARM_RSI POSTURE_COEF DIGIT_COEF CONTACT_RSI LOOP_EVAL TEACHER_SAMPLER STOP_AFTER FRAMES CANDIDATE_BANK
tag=${TAG:-distill28}
stage=${1:?stage}
root="$PWD/outputs/$tag"
case "$stage" in
 teacher)
   unset GRIP_PARENT
   export ALIGNED_NATIVE=1 GRIP_DIRECT=1
   exec bash scripts/raw_teacher.sh "$tag";;
 review)
   export ALIGNED_NATIVE=1 CARD=5
   unset CARDS
   bash scripts/raw_teacher.sh "${tag}_final" "$root/teacher/final.pt"
   evaldir="$PWD/outputs/eval/${tag}_final"
   CUDA_VISIBLE_DEVICES='' python scripts/thumb_side.py "$evaldir/native.trace.npz" "$evaldir"
   exit;;
 student1) prev=teacher;updates=600;cross=0;lr=0.0005;;
 student2) prev=student1;updates=2000;cross=0.45;lr=0.0001;;
 student3) prev=student2;updates=1800;cross=0.45;lr=0.00005;;
 *) exit 2;;
esac
unset ALIGNED_NATIVE TRAIN_REPLAY
export GPU_IDS=$CARDS CROSS_MODE_PROBABILITY=$cross OPEN_CONDITION=0 STRATEGY=aligned
export RUN_DIR="$root/$stage" AA_RUN_STATE_DIR="$root/$stage/completion"
parent=$(realpath -e "${2:-$root/$prev/final.pt}")
test ! -e "$RUN_DIR/wandb/latest-run" || exit 2
mkdir -p "$AA_RUN_STATE_DIR"
git rev-parse HEAD > "$RUN_DIR/code_revision.txt"
ranks=$(awk -F, '{print NF}' <<<"$CARDS")
args=()
if [[ ${PALM27:-0} == 1 ]];then
    args+=("+task.observation.mode.hand_request.palm_pose=true")
fi
if [[ $stage == student3 ]];then
    args+=(algo.goal_only_ppo=true)
else
    args+=("task.reward.object.generated_state_tracking.bank_path=$HOI_ROLLOUT_DIR/bank.npz")
fi
bash scripts/train_minimal_stage.sh "$stage" "$parent" \
  "task.command.motion_path=$HOI_ARCHIVE" "task.observation.mode.hand_request.bank_path=$HOI_ROLLOUT_DIR/bank.npz" \
  "task.observation.mode.hand_request.pair_path=$HOI_ROLLOUT_DIR/reference_pairs.npz" \
  '~task.observation.extero.object_goal_progress' '~task.observation.extero.target_pos_b' '~task.observation.extero.target_rot_b' \
  'algo.teacher_keys=[goal,future,extero,policy]' 'algo.privileged_in_keys=[goal,future]' \
  'algo.condition_keys=[longterm,mode]' algo.flat_tracking=true algo.tracking_prior=true algo.gru_reads_mode=true \
  "algo.lr=$lr" "algo.num_minibatches=$((4*ranks))" "task.num_envs=$NENV" \
  "total_frames=$((NENV*32*ranks*${UPDATES:-$updates}))" ++task.sim.physx.gpu_max_rigid_patch_count=524288 \
  wandb.mode=offline +task.command.reference_reset=true eval=false checkpoint_interval=50 upload_interval=200 "exp_name=${tag}_$stage" "${args[@]}"
ck=$(python -c 'import yaml,sys;print(yaml.safe_load(open(sys.argv[1]))["run_dir"]+"/checkpoint_final.pt")' "$AA_RUN_STATE_DIR/run_state.yaml")
test -s "$ck"
ln -sfn "$ck" "$RUN_DIR/final.pt"
