#!/bin/bash
# Sidecar only. No writes to training checkpoints, no other dependency on this analysis.
set -eo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
dirs=(outputs/eval/distill28_final)
for run in grip28 grip_contact28;do
    status=outputs/$run/job.exit
    until [[ -s "$status" ]];do
        if ! tmux has-session -t "=$run" 2>/dev/null;then
            test -s "$status" || { echo "Missing $status";exit 1; }
        fi
        sleep 15
    done
    test "$(cat "$status")" = 0
    evaldir="outputs/eval/${run}_final"
    test -s "$evaldir/thumb.json"
    # Run separately from Palm's checkpoint guard.
    if [[ $run == grip28 ]];then
        python scripts/grip_review.py "$evaldir"
    else
        for _ in {1..30};do
            [[ -s "$evaldir/duration.json" ]] && break
            sleep 5
        done
        test -s "$evaldir/duration.json" || python scripts/grip_review.py "$evaldir"
    fi
    python scripts/closure_audit.py "$evaldir"
    dirs+=("$evaldir")
    python scripts/grip_pair.py "${dirs[@]}"
done
