#!/bin/bash
# Train and evaluate offline distillation of physical contact decisions.
set -eo pipefail
source "$(dirname "$0")/env.sh"
d=${1:-outputs/kd28}
parent=${2:-outputs/select28}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 CARD=${CARD:-6}
preview_cpu() { CUDA_VISIBLE_DEVICES='' python "$@"; }
mkdir -p "$d"
exec 9>"$d/cycle.lock"
flock -n 9
if [[ ${JOIN_DATA:-0} == 1 ]];then
    until test -s "$d/train.exit";do sleep 5;done
    test "$(cat "$d/train.exit")" = 0
fi
for phase in train test;do
    if [[ $phase == test && ! -s "$d/updated/training.json" ]];then
        preview_cpu scripts/preview_distill.py "$d" --parent "$parent"
    fi
    if [[ ! -s "$d/$phase/precommit.sha256" ]];then
        if [[ $phase == train ]];then
            preview_cpu scripts/rank_pool.py "$d" --base "$parent/updated" --seed 310385
        else
            preview_cpu scripts/rank_pool.py "$d" --base "$parent/updated" --seed 610387 --test --kd
        fi
    fi
    (cd "$d/$phase";sha256sum -c precommit.sha256)
    if [[ ! -s "$d/$phase/wrist.npz" ]];then
        bash scripts/her_physics.sh "$d/$phase" >"$d/$phase.log" 2>&1
    fi
    test -s "$d/$phase/wrist.trace.npz"
    test ! -s "$d/$phase/wrist_physics_errors.log"
done
preview_cpu scripts/rank_report.py "$d"
preview_cpu tests/selection_test.py "$d"
