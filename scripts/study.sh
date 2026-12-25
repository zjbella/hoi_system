#!/bin/bash
# Fit a second scorer to the newly generated proposals and run paired ablations.
# No changes to the measured actor or the train/test split.
set -eo pipefail
cd "$(dirname "$0")/.."
actor=${1:?student2, program, or wrist}
ck=$(realpath -e "${2:?checkpoint}")
d=$(realpath -m "${3:?calibration directory}")
variant=${4:-transfer}
card=${CARD:-1}
bash scripts/calibrate.sh "$actor" "$ck" "$d" feedback
source scripts/env.sh
unset LOOP_EVAL LOOP_RESULT EVENT_EVAL TEACHER_SAMPLER FIDELITY_STEPS AA_RUN_STATE_DIR
export POLICY="$ck" CARD=$card TRAIN_REPLAY=off HOI_PHYSICS=weave PROGRAM_DIM=${PROGRAM_DIM:-33}
if [[ ! -e "$d/refreshed/scores.json" ]]; then
 python scripts/outcomes.py "$d/refreshed" "$d/factor" "$d/support" "$d/fresh" --actor "$actor" >"$d/refreshed.log"
fi
echo "$(date -Is) refreshed"
t="$d/causal_$variant"
if [[ ! -s $t/pool.npz ]];then
 python scripts/causal.py "$d" --actor "$actor" --variant "$variant"
fi
if [[ ! -s $t/$actor.npz ]];then
 RECORD=film bash scripts/evaluate.sh "$t" "$actor" > "$t/$actor.log" 2>&1
fi
python scripts/causal.py "$d" --actor "$actor" --variant "$variant" --report
python scripts/diagnose.py "$d/matched" --actor "$actor"
python scripts/diagnose.py "$d/factor" --actor "$actor"
