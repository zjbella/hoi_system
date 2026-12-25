#!/bin/bash
# Four starts per teacher. Diagnostic only, report origin games separately.
set -eo pipefail
source "$(dirname "$0")/env.sh"
export RECORD=all PROBE_WINDOWS=1 HOI_PHYSICS=weave PROGRAM_DIM=33
out=$(realpath -m "${2:?independent probe destination}")
mkdir -p "$out"
if [[ ! -s $out/native.trace.npz ]];then
 if [[ $1 == old ]];then
   export TASK_NAME=G1HoiObjGrip TEACHER_SAMPLER="$out" RUN_DIR="$out/hydra"
   bash scripts/train_minimal_stage.sh teacher checkpoint_path="$PWD/outputs/previous/grip1300.pt" task.num_envs=840 algo.use_ddp=false eval=false wandb.mode=offline
 else
   TRACK_TASK=${TRACK_TASK:-G1HoiObjTrackOpposition} bash scripts/check_teacher.sh "$1" "$out"
 fi
fi
test -s "$out/report.json"
python scripts/grasp_audit.py "$out"
