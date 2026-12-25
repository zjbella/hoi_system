#!/bin/bash
# Test sensitivity to small state errors and changes of mass after choosing a command.
set -eo pipefail
source "$(dirname "$0")/env.sh"
actor=${1:?actor}
export POLICY=$(realpath -e "${2:?evaluated policy}")
root=$(realpath -e "${3:?calibration outputs}")
d="$root/stress"
export PROGRAM_DIM=${PROGRAM_DIM:-33} HOI_PHYSICS=weave TRAIN_REPLAY=off
mkdir -p "$d"
exec 5>"$d/play.lock"
flock -n 5
if ! test -s "$d/precommit.sha256";then python scripts/stress.py "$root";fi
if ! test -s "$d/$actor.npz";then
    RECORD=film bash scripts/evaluate.sh "$d" "$actor" > "$d/$actor.log" 2>&1
fi
test -s "$d/$actor.trace.npz"
python scripts/stress.py "$root" --actor "$actor" --report
