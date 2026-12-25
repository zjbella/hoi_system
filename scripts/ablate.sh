#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
d=outputs/anchor_only
mkdir -p "$d"
if [[ ! -s $d/pool.npz ]];then
 CUDA_VISIBLE_DEVICES="$CARD" python scripts/propose.py "$d" --support --independent --anchor-only --steps 0
fi
if [[ ! -s $d/wrist.npz ]];then bash scripts/evaluate.sh "$d" wrist >"$d/eval.log" 2>&1;fi
python scripts/select_mode.py "$d" --frozen outputs/support01/wrist_score.pt
