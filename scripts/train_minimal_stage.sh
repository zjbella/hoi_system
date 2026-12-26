#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
framework=${AA_FRAMEWORK_ROOT:-$(dirname "$root")/active-adaptation}
stage=${1:?Usage: train_minimal_stage.sh teacher|student1|student2|student3 [checkpoint] [Hydra overrides...]}
shift
run_dir=${RUN_DIR:-$root/outputs/contact_precision/$stage}
if [[ "$stage" == student1 && -z ${LOOP_EVAL:-} && -e "$(dirname "$run_dir")/.require_teacher_pass" ]]; then
  if [[ ! -s "$(dirname "$run_dir")/teacher.accepted.sha256" ]] ||
     ! (cd "$(dirname "$run_dir")" && sha256sum --check teacher.accepted.sha256); then
    echo "Teacher review pending. Keeping all checkpoints, pausing before distillation." >&2
    exit 75
  fi
fi
checkpoint=()
physics=${HOI_PHYSICS:-legacy}
extra=("+task.objects.object.physics=$physics" "+task.command.physics=$physics")
case "$stage" in
  teacher)
    algo=hoi.ppo_distill
    if [[ ${WARM_RSI:-0} == 1 ]];then extra+=("task.input.action.actions.0._target_=RestartJointPosition");fi
    extra+=("algo.symaug=True" "task.observation.mode.hand_request.tracking_only=true")
    ;;
  student1|student2)
    checkpoint=("checkpoint_path=${1:?Previous stage checkpoint required}")
    shift
    if [[ "$stage" == student1 ]]; then 
      algo=hoi.ppo_distill_stu
      extra+=("total_frames=300000000")
    else
      algo=hoi.ppo_distill_stu2
      # Only the first transition from the masked Student1 direct branch.
      # Never initialize or overwrite weights when evaluating or resuming S2.
      parent=${checkpoint[0]#checkpoint_path=}
      if [[ -z ${LOOP_EVAL:-} && ${OPEN_CONDITION:-1} == 1 &&
            "$parent" == */student1/final.pt && " $* " == *" algo.tracking_prior=true "* ]];then
        if [[ ${HOI_CONFIG_ONLY:-0} != 1 ]]; then
          "$framework/venv/isaac51/.venv/bin/python" "$root/scripts/open_condition.py" "$parent" "$run_dir/initial.pt"
        fi
        checkpoint=("checkpoint_path=$run_dir/initial.pt")
      fi
    fi
    ;;
  student3)
    transfer_parent=$1
    checkpoint=("checkpoint_path=${1:?Previous stage checkpoint required}")
    shift
    export TASK_NAME=G1HoiObjStudent3A
    if [[ " $* " == *" task=G1HoiObjTransport "* ]];then
      pipeline_root=$(dirname "$run_dir")
      # A full run calibrates the exact Student2 checkpoint immediately before
      # Student3. A standalone stage or any evaluation stays side-effect free.
      if [[ -z ${LOOP_EVAL:-} && ( ${FRESH_FEEDBACK:-0} == 1 || -f "$pipeline_root/.fresh_feedback" ) ]];then
        bridge="$pipeline_root/stage2_feedback"
        MEASURE_CARDS="${GPU_IDS:-${CARD:-1}}" bash "$root/scripts/calibrate.sh" student2 "$transfer_parent" "$bridge" feedback
        test -s "$bridge/replay/feedback.npz"
        export TRAIN_REPLAY="$bridge/replay"
      fi
      export TRAIN_REPLAY=${TRAIN_REPLAY:-off}
      if [[ "$TRAIN_REPLAY" == off ]];then unset TRAIN_REPLAY;fi
    fi
    algo=hoi.ppo_distill_stu2
    extra+=("total_frames=300000000")
    ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
if [[ "$stage" != teacher ]]; then
  extra+=("+task.observation.mode.hand_request.cross_probability=${CROSS_MODE_PROBABILITY:-0.45}")
fi
cd "$framework"
export WANDB_ENTITY=${WANDB_ENTITY:-G1_Hoi}
export WANDB_MODE=offline
launch=(scripts/launch_ddp.py "${GPU_IDS:-4,5,6,7}" "$root/scripts/train_generator_minimal.py")
if [[ ${HOI_CONFIG_ONLY:-0} == 1 ]]; then
  launch=("$root/scripts/train_generator_minimal.py" --cfg job)
fi
exec "$framework/venv/isaac51/.venv/bin/python" "${launch[@]}" \
  "task=${TASK_NAME:-G1HoiObj}" "task.observation.mode.hand_request.strategy=${STRATEGY:-aligned}" "algo=$algo" \
  'algo.teacher_keys=[policy,extero,goal,longterm,future,mode]' \
  "algo.privileged_in_keys=${PRIV_KEYS:-[future,goal]}" \
  'algo.student_keys=[policy,extero,longterm,mode]' \
  'algo.in_keys=[policy,extero,goal,future,longterm,mode,supervision]' \
  'algo.condition_keys=[mode]' \
  algo.muon=True task.num_envs=4096 total_frames=1000000000 \
  "exp_name=structured_contact_$stage" \
  "hydra.run.dir=$run_dir" "${extra[@]}" "${checkpoint[@]}" "$@"
