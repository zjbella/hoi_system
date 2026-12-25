#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
d=${1:-outputs/support01}
mkdir -p "$d"
exec 8>"$d/lock"
flock -n 8
if [[ ! -s $d/pool.npz ]];then
 CUDA_VISIBLE_DEVICES="$CARD" python scripts/propose.py "$d" --support --independent
fi
if [[ ! -s $d/wrist.npz ]];then bash scripts/evaluate.sh "$d" wrist >"$d/eval.log" 2>&1;fi
python scripts/select_mode.py "$d"
