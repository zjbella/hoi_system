#!/bin/bash
# Primary experiment. Budget in optimizer updates; same count when changing per-rank capacity.
set -eo pipefail
cd "$(dirname "$0")/.."
export CARDS=${CARDS:-0,1,2,3} NENV=${NENV:-8192} PROGRAM_DIM=${PROGRAM_DIM:-33}
export TRAIN_REPLAY=${TRAIN_REPLAY:-"$PWD/outputs/support01"}
ranks=$(awk -F, '{print NF}' <<<"$CARDS")
batch=$((32*ranks*NENV))
export TEACHER_FRAMES=$((batch*${TEACHER_UPDATES:-1600}))
export S1_FRAMES=$((batch*${S1_UPDATES:-400}))
export S2_FRAMES=$((batch*${S2_UPDATES:-1100}))
export S3_FRAMES=$((batch*${S3_UPDATES:-1350}))
echo "cards=$CARDS, env/rank=$NENV, command=$PROGRAM_DIM, global batch=$batch, actor replay=$TRAIN_REPLAY"
bash scripts/stages.sh "${1:-main33}"
