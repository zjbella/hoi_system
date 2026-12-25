#!/bin/bash
# Compare successful requests vs the motions the policy actually executed.
set -eo pipefail
source "$(dirname "$0")/env.sh"
actor=${1:?actor}
export POLICY=$(realpath -e "${2:?policy}")
root=$(realpath -e "${3:?calibration directory}")
d="$root/sources_transfer"
export HOI_PHYSICS=weave PROGRAM_DIM=${PROGRAM_DIM:-33} TRAIN_REPLAY=off
mkdir -p "$d"
exec 6>"$d/experiment.lock"
flock -n 6
test -s "$root/refreshed/effects.pt"
g="$root/factor"
if ! python -c 'import numpy as n,sys;assert "event_tick" in n.load(sys.argv[1])' "$g/$actor.motions.npz" 2>/dev/null;then
   # Earlier pilot archives stored the first bilateral force, not the first
   # confirmed cue. Do a fresh measurement without disturbing original evidence.
   g="$root/synchronized"
   mkdir -p "$g"
   if ! test -e "$g/pool.npz";then ln -s "$root/factor/pool.npz" "$g/pool.npz";fi
   [[ "$g/pool.npz" -ef "$root/factor/pool.npz" ]]
   if ! test -s "$g/$actor.npz";then COLLECT_CLIPS=1 bash scripts/evaluate.sh "$g" "$actor" > "$g/$actor.log" 2>&1;fi
fi
if ! test -s "$d/precommit.sha256";then python scripts/causal.py "$root" --actor "$actor" --sources "$g";fi
if ! test -s "$d/$actor.npz";then RECORD=film bash scripts/evaluate.sh "$d" "$actor" > "$d/$actor.log" 2>&1;fi
python scripts/causal.py "$root" --actor "$actor" --sources "$g" --report
