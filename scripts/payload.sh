#!/bin/bash
# Compare a fixed command against a payload-aware selector and flow.
set -eo pipefail
source "$(dirname "$0")/env.sh"
actor=${1:?actor}
export POLICY=$(realpath -e "${2:?evaluated policy}")
root=$(realpath -e "${3:?calibration outputs}")
d="$root/payload"
export PROGRAM_DIM=${PROGRAM_DIM:-33} HOI_PHYSICS=weave TRAIN_REPLAY=off
mkdir -p "$d"
exec 5>"$d/play.lock"
flock -n 5
if ! test -s "$d/precommit.sha256";then python scripts/payload.py "$root";fi
if ! test -s "$d/$actor.npz";then
    RECORD=film bash scripts/evaluate.sh "$d" "$actor" > "$d/$actor.log" 2>&1
fi
test -s "$d/$actor.trace.npz"
python scripts/payload.py "$root" --actor "$actor" --report
