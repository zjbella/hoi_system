#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
export EVENT_EVAL="$PWD/outputs/previous/grip_eval" GPU_IDS="${CARD:-5}"
export RUN_DIR="$EVENT_EVAL/hydra" TEACHER_TRACE=median RECORD_TRACES=1 WRIST_TEACHER_AUDIT=1
export CONTACT_AUDIT=1 TASK_NAME=G1HoiObjGrip
ck=$PWD/outputs/previous/grip1300.pt
cd ../hoi_bank
export PROJECT=$PWD PYTHONPATH="$PWD/src:$PYTHONPATH"
bash scripts/train_minimal_stage.sh teacher checkpoint_path="$ck" task.num_envs=630 algo.use_ddp=false wandb.mode=offline eval=false
test -e "$EVENT_EVAL/traces.npz"
python scripts/audit_patch.py "$EVENT_EVAL"
