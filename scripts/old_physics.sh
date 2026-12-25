#!/bin/bash
# Fix the historical observation, actions, targets and reset; only change object physics.
set -eo pipefail
source "$(dirname "$0")/env.sh"
export TASK_NAME=G1HoiObjGrip RECORD=${RECORD:-test}
for profile in "${@:-weave}";do
  export HOI_PHYSICS="$profile" TEACHER_SAMPLER="$PWD/outputs/old_grip_$profile"
  export RUN_DIR="$TEACHER_SAMPLER/hydra"
  mkdir -p "$TEACHER_SAMPLER"
  if [[ -s $TEACHER_SAMPLER/report.json ]];then continue;fi
  bash scripts/train_minimal_stage.sh teacher checkpoint_path="$PWD/outputs/previous/grip1300.pt" task.num_envs=210 \
    algo.use_ddp=false eval=false wandb.mode=offline > "$TEACHER_SAMPLER/eval.log" 2>&1
  test -s "$TEACHER_SAMPLER/report.json"
  echo "Evaluated $profile"
done
