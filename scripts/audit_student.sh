#!/bin/bash
# Compare the exact same A, donor B, prior and repeated A under goal-only execution.
set -eo pipefail
source "$(dirname "$0")/env.sh"
actor=${1:?student1, student2 or program}
export POLICY=$(realpath -e "${2:?checkpoint}")
d=$(realpath -m "${3:?destination}")
export HOI_PHYSICS=weave PROGRAM_DIM=${PROGRAM_DIM:-33} TRAIN_REPLAY=off
mkdir -p "$d"
exec 7>"$d/play.lock"
flock -n 7
sig="$(sha256sum "$POLICY") $actor $PROGRAM_DIM $HOI_PHYSICS"
if [[ -e "$d/identity" && $(cat "$d/identity") != "$sig" ]];then
 echo "Choose a new directory for this checkpoint" >&2;exit 1
fi
echo "$sig" >"$d/identity"
if ! test -s outputs/matched/pool.npz; then python scripts/matched.py outputs/matched --reference-clock; fi
if ! test -e "$d/pool.npz";then ln -s "$PWD/outputs/matched/pool.npz" "$d/pool.npz";fi
[[ "$d/pool.npz" -ef outputs/matched/pool.npz ]]
export EXPLAIN_ACTOR=1 CHECK_CONTROLLER=1
if [[ "$actor" == student1 ]];then export CHECK_CONTROLLER=0;fi
if [[ ! -s "$d/$actor.npz" ]]; then
    RECORD=test bash scripts/evaluate.sh "$d" "$actor" >"$d/$actor.log" 2>&1
fi
test -s "$d/$actor.trace.npz"
python scripts/diagnose.py "$d" --actor "$actor"
python scripts/adherence.py "$d" --actor "$actor"
python scripts/contact_sensitivity.py "$d" --actor "$actor"
