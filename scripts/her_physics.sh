#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
d=${1:?prepared train or test directory}
export HOI_PHYSICS=weave CARD=${CARD:-7} RECORD=all TRAIN_REPLAY=off
export HOI_ARCHIVE=$(realpath -e ../weave24/newrl/data/weave/smalltable_rollout.npz)
export HOI_ROLLOUT_DIR="$PWD/outputs/rollout4/inputs"
unset LOOP_EVAL TEACHER_SAMPLER ALIGNED_NATIVE EXPORTED_ACTOR COLLECT_CLIPS CANDIDATE_BANK
test ! -e "$d/wrist.npz"
(cd "$d"; sha256sum -c precommit.sha256)
free=$(nvidia-smi -i "$CARD" --query-gpu=memory.free --format=csv,noheader,nounits)
((free>=17000)) || { echo "Insufficient headroom on GPU $CARD";exit 3; }
bash scripts/evaluate.sh "$d" wrist
test -s "$d/wrist.trace.npz"
