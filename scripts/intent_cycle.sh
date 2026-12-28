#!/bin/bash
# Rebuild the verified hindsight update from a frozen parent and its traces.
set -eo pipefail
source "$(dirname "$0")/env.sh"
root=${1:-outputs/intent28}
parent=${2:-outputs/her28}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
run_cpu_stage() { CUDA_VISIBLE_DEVICES='' python "$@"; }
mkdir -p "$root"
exec 9>"$root/cycle.lock"
flock -n 9
for stage in replay test; do
    d="$root/$stage"
    if [[ $stage == test && ! -s "$root/updated/training.json" ]];then
        run_cpu_stage scripts/intent_train.py "$root" --parent "$parent"
    fi
    if ! test -s "$d/precommit.sha256";then
        if [[ $stage == replay ]];then
            run_cpu_stage scripts/intent_replay.py "$root" --parent "$parent"
        else
            run_cpu_stage scripts/intent_trial.py "$root" --parent "$parent"
        fi
    fi
    (cd "$d"; sha256sum -c precommit.sha256)
    if ! test -s "$d/wrist.npz";then
        bash scripts/her_physics.sh "$d" >"$d/physics.log" 2>&1
    fi
    test -s "$d/wrist.trace.npz"
    test -e "$d/wrist_physics_errors.log"
    test ! -s "$d/wrist_physics_errors.log"
done
run_cpu_stage scripts/intent_report.py "$root"
