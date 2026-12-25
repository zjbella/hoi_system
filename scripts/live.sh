#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
state=${1:?batched task inputs}
model=${2:?directory containing flow, support and score checkpoints}
dest=${3:?output directory}
actor=${4:-wrist}
python scripts/live.py "$state" "$model" "$dest" --actor "$actor"
bash scripts/evaluate.sh "$dest" "$actor" >"$dest/eval.log" 2>&1
tail -n 12 "$dest/eval.log" |grep Completed
