#!/bin/bash
# Run in hoi_system, optionally joining an already started data collection.
set -eo pipefail
source "$(dirname "$0")/env.sh"
d=${1:-outputs/select28}
base=${2:-outputs/intent28/updated}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 CARD=${CARD:-6}
selection_cpu() { CUDA_VISIBLE_DEVICES='' python "$@"; }
mkdir -p "$d"
exec 9>"$d/lock"
flock -n 9
if [[ ${JOIN_DATA:-0} == 1 ]];then
    until test -s "$d/train.exit";do sleep 5;done
    test "$(cat "$d/train.exit")" = 0
fi
for phase in train test;do
    if [[ $phase == test && ! -s "$d/updated/training.json" ]];then
        selection_cpu scripts/select_rank.py "$d" --base "$base"
    fi
    if [[ ! -s "$d/$phase/precommit.sha256" ]];then
        if [[ $phase == train ]];then
            selection_cpu scripts/rank_pool.py "$d" --base "$base" --seed 490217
        else
            selection_cpu scripts/rank_pool.py "$d" --base "$base" --seed 394051 --test
        fi
    fi
    (cd "$d/$phase";sha256sum -c precommit.sha256)
    if [[ ! -s "$d/$phase/wrist.npz" ]];then
        bash scripts/her_physics.sh "$d/$phase" >"$d/$phase.log" 2>&1
    fi
    test -s "$d/$phase/wrist.trace.npz"
    test ! -s "$d/$phase/wrist_physics_errors.log"
done
selection_cpu scripts/rank_report.py "$d"
