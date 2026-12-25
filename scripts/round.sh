#!/bin/bash
# Rerunnable, no overwriting completed simulator rollouts. Reuse the scorer on fresh samples.
set -eo pipefail
source "$(dirname "$0")/env.sh"
export CARD=${CARD:-6}
root="${1:-outputs/cycle01}"
mkdir -p "$root"
exec 8>"$root/round.lock"
flock -n 8
for round in r0 r1; do
 d=$root/$round
 mkdir -p "$d"
 args=()
 score=()
 if [[ $round == r1 ]];then
   test -s "$root/r0/feedback.npz" || { echo "No successful training episodes; skip feedback update";exit 3; }
   args=(--parent "$root/r0" --seed 83 --steps 400)
   score=(--frozen "$root/r0/wrist_score.pt")
 fi
 if [[ ! -s $d/pool.npz ]];then
   CUDA_VISIBLE_DEVICES="$CARD" python scripts/propose.py "$d" "${args[@]}"
 fi
 if [[ ! -s $d/wrist.npz ]];then
   bash scripts/evaluate.sh "$d" wrist >"$d/eval.log" 2>&1
 fi
 python scripts/select_mode.py "$d" "${score[@]}"
done
