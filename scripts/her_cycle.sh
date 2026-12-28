#!/bin/bash
# Fixed 3BC executor. Two generator updates from identical initial weights.
set -eo pipefail
source "$(dirname "$0")/env.sh"
root=${1:-outputs/her28}
base=${BASE_FLOW:-outputs/geom28/updated}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
run_cpu_stage() { CUDA_VISIBLE_DEVICES='' python "$@"; }
mkdir -p "$root"
exec 9>"$root/cycle.lock"
flock -n 9
for stage in train verify test; do
    d="$root/$stage"
    if [[ $stage == test ]]; then
        run_cpu_stage scripts/her_fit.py "$root" --base "$base"
    fi
    if ! test -s "$d/precommit.sha256";then
        case "$stage" in
            train) run_cpu_stage scripts/her_pool.py "$root" --base "$base" ;;
            verify) run_cpu_stage scripts/her_verify.py "$root" ;;
            test) run_cpu_stage scripts/her_pool.py "$root" --base "$base" --test ;;
        esac
    fi
    (cd "$d"; sha256sum -c precommit.sha256)
    if ! test -s "$d/wrist.npz";then
        bash scripts/her_physics.sh "$d" >"$d/physics.log" 2>&1
    fi
    test -s "$d/wrist.trace.npz"
    test -e "$d/wrist_physics_errors.log"
    test ! -s "$d/wrist_physics_errors.log"
done
run_cpu_stage scripts/her_report.py "$root"
