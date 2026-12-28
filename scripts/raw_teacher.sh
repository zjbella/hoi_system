#!/bin/bash
# Reference tracker. FLAT_DISTILL=1 publishes a checked transfer layout for Student1.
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
algo=ppo_symaug
if [[ ${FLAT_DISTILL:-0} == 1 ]];then
  algo=hoi.ppo_distill
  args+=(algo.flat_tracking=true algo.symaug=true algo.store_transitions=true
         'algo.teacher_keys=[goal,future,extero,policy]' 'algo.privileged_in_keys=[goal,future]')
fi
if [[ ${ARCHIVE:-source} == rollout ]];then
  archive=$(realpath -e ../weave24/newrl/data/weave/smalltable_rollout.npz)
  args+=("task.command.motion_path=$archive")
elif [[ ${ARCHIVE:-source} != source ]];then exit 2
fi
if [[ $ranks == 1 ]];then args+=(algo.use_ddp=false);fi
if [[ -n ${HOI_ROLLOUT_DIR:-} ]]; then
  [[ ${ARCHIVE:-source} == rollout ]] || exit 2
  if [[ $ranks -gt 1 ]]; then args+=(algo.use_ddp=true "algo.num_minibatches=$((4*ranks))"); fi
fi
if [[ -z ${2:-} && -e $RUN_DIR/wandb/latest-run ]];then echo "Use a fresh tag" >&2; exit 2; fi
if [[ -n ${2:-} ]]; then
  export TEACHER_SAMPLER="$root/outputs/eval/$tag" RECORD=all
  export RUN_DIR="$TEACHER_SAMPLER/hydra"
  if [[ ${ARCHIVE:-source} == rollout ]];then N=209;else N=210;fi
  args+=("checkpoint_path=$(realpath -e "$2")")
fi
if [[ ( ${GRIP_DIRECT:-0} == 1 || -n ${GRIP_PARENT:-} ) && -z ${2:-} ]];then
  [[ $algo == hoi.ppo_distill && $ARCHIVE == rollout && ${ALIGNED_NATIVE:-0} == 1 ]] || exit 2
  if [[ ${GRIP_DIRECT:-0} == 1 ]];then
    [[ -z ${GRIP_PARENT:-} ]] || exit 2
    duration=0  # continuous bonus only during actual loaded opposition
  else
    duration=10
    args+=("checkpoint_path=$(realpath -e "$GRIP_PARENT")" algo.lr=0.0001)
  fi
  args+=(
         '+task.observation.mode={hand_request:{bank_path:"",pair_path:"",strategy:aligned,tracking_only:true,native_only:true,track_points:true,arm_points:true,wrist_only:true,program:true,command_dim:33}}'
         "+task.reward.object.reference_opposition={weight:2.0,strict_load:true,closure_frames:$duration,release_frames:5}")
fi
mkdir -p "$RUN_DIR" "$AA_RUN_STATE_DIR"
git rev-parse HEAD >"$RUN_DIR/code_revision.txt"
cd "$AA_FRAMEWORK_ROOT"
launch=(scripts/launch_ddp.py "$GPU_IDS" "$root/scripts/train_generator_minimal.py")
if [[ ${TEACHER_PRINT_CONFIG:-0} == 1 ]];then
  launch=("$root/scripts/train_generator_minimal.py" --cfg job)
fi
"$AA_FRAMEWORK_ROOT/venv/isaac51/.venv/bin/python" "${launch[@]}" \
 task=G1HoiObjNew algo="$algo" 'algo.in_keys=[policy,extero,goal,future]' algo.muon=True algo.entropy_coef=0.0005 discard_unused_obs=false \
 task.num_envs="$N" eval=false wandb.mode=offline checkpoint_interval=50 upload_interval=200 \
 ++task.sim.physx.gpu_max_rigid_patch_count=524288 total_frames="$((N*32*ranks*${TEACHER_UPDATES:-3200}))" \
 "exp_name=raw_$tag" "hydra.run.dir=$RUN_DIR" "${args[@]}"
if [[ ${TEACHER_PRINT_CONFIG:-0} == 1 ]];then exit 0;fi
if [[ -z ${2:-} ]];then
 ck=$(python -c 'import yaml,sys;print(yaml.safe_load(open(sys.argv[1]))["run_dir"]+"/checkpoint_final.pt")' "$AA_RUN_STATE_DIR/run_state.yaml")
 test -s "$ck"
 ln -sfn "$ck" "$RUN_DIR/final.pt"
fi
