#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
framework=${AA_FRAMEWORK_ROOT:-$(dirname "$root")/active-adaptation}
stage=${1:?Usage: train_minimal_stage.sh teacher|student1|student2|student3 [checkpoint] [Hydra overrides...]}
shift
run_dir=${RUN_DIR:-$root/outputs/contact_precision/$stage}
checkpoint=()
physics=${HOI_PHYSICS:-legacy}
extra=("+task.objects.object.physics=$physics" "+task.command.physics=$physics")
case "$stage" in
  teacher)
    algo=hoi.ppo_distill
    extra+=("algo.symaug=True" "task.observation.mode.hand_request.tracking_only=true")
    ;;
  student1|student2)
    checkpoint=("checkpoint_path=${1:?Previous stage checkpoint required}")
    shift
    if [[ "$stage" == student1 ]]; then 
      algo=hoi.ppo_distill_stu
      extra+=("total_frames=300000000")
    else algo=hoi.ppo_distill_stu2; 
    fi
    ;;
  student3)
    checkpoint=("checkpoint_path=${1:?Previous stage checkpoint required}")
    shift
    export TASK_NAME=G1HoiObjStudent3A
    if [[ " $* " == *" task=G1HoiObjTransport "* ]];then
      export TRAIN_REPLAY=${TRAIN_REPLAY:-"$root/outputs/r0"}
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
exec "$framework/venv/isaac51/.venv/bin/python" scripts/launch_ddp.py "${GPU_IDS:-4,5,6,7}" \
  "$root/scripts/train_generator_minimal.py" \
  "task=${TASK_NAME:-G1HoiObj}" "task.observation.mode.hand_request.strategy=${STRATEGY:-aligned}" "algo=$algo" \
  'algo.teacher_keys=[policy,extero,goal,longterm,future,mode]' \
  "algo.privileged_in_keys=${PRIV_KEYS:-[future,goal]}" \
  'algo.student_keys=[policy,extero,longterm,mode]' \
  'algo.in_keys=[policy,extero,goal,future,longterm,mode,supervision]' \
  'algo.condition_keys=[mode]' \
  algo.muon=True task.num_envs=4096 total_frames=1000000000 \
  "exp_name=structured_contact_$stage" \
  "hydra.run.dir=$run_dir" "${extra[@]}" "${checkpoint[@]}" "$@"
