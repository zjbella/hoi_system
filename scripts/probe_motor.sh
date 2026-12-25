#!/bin/bash
# Privileged physical intervention in the teacher ONLY. Disjoint output names.
set -eo pipefail
source "$(dirname "$0")/env.sh"
export MOTOR_TEST=1 RECORD=all HOI_PHYSICS=weave PROGRAM_DIM=33
export TEACHER_SAMPLER=$(realpath -m "${2:?new comparison directory}")
export RUN_DIR=$TEACHER_SAMPLER/hydra
mkdir -p "$TEACHER_SAMPLER"
if [[ "$1" == old ]];then
  export TASK_NAME=G1HoiObjGrip
  bash scripts/train_minimal_stage.sh teacher checkpoint_path="$PWD/outputs/previous/grip1300.pt" task.num_envs=375 algo.use_ddp=false eval=false wandb.mode=offline
else
  TRACK_TASK=${TRACK_TASK:-G1HoiObjTrackOpposition} bash scripts/check_teacher.sh "$1" "$TEACHER_SAMPLER"
fi
test -s "$TEACHER_SAMPLER/report.json"
python scripts/split_probe.py "$TEACHER_SAMPLER"
