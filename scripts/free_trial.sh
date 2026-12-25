#!/bin/bash
# Standalone generation on explicit robot states. Independently test transfer in Isaac.
set -eo pipefail
source "$(dirname "$0")/env.sh"
actor=${1:?actor}
export POLICY=$(realpath -e "${2:?evaluated policy}")
root=$(realpath -e "${3:?calibration outputs}")
d="$root/free"
export PROGRAM_DIM=${PROGRAM_DIM:-33} HOI_PHYSICS=weave TRAIN_REPLAY=off
mkdir -p "$d"
exec 5>"$d/play.lock"
flock -n 5
if ! test -s "$d/precommit.sha256";then
    python scripts/free_trial.py input "$d"
    python scripts/generate.py "$d/input.npz" "$root/refreshed" "$d/selected" --k 8 --seed 6516
    python scripts/free_trial.py declare "$d"
fi
if [[ $actor == program || $actor == student2 ]];then
    export EXPLAIN_ACTOR=1 CHECK_CONTROLLER=1
    python scripts/export_student.py "$POLICY" "$root/controller"
fi
if ! test -s "$d/$actor.npz";then
    RECORD=all bash scripts/evaluate.sh "$d" "$actor" > "$d/$actor.log" 2>&1
fi
test -s "$d/$actor.trace.npz"
python scripts/free_trial.py report "$d" --actor "$actor"
