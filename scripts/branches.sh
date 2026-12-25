#!/bin/bash
# Fixed-budget Student3 comparisons. No shared optimizer, no new training labels.
# Requires a real evaluated Student2 and its newly measured requests. Run on
# separate cards while the long Student3 is training.
set -eo pipefail
source "$(dirname "$0")/env.sh"
parent=${1:-physics33}
root="$PWD/outputs/$parent"
feedback="$root/stage2_feedback"
s2=$(realpath -e "$root/student2/final.pt")
test -s "$feedback/replay/feedback.npz"
test -s "$feedback/matched/student2.reset.npz"
export CARDS=${CARDS:-2,3} NENV=${NENV:-8192} S3_UPDATES=${S3_UPDATES:-240}
export HOI_PHYSICS=weave FRESH_FEEDBACK=0
unset STOP_AFTER LOOP_EVAL FIDELITY TEACHER_SAMPLER
mkdir -p "$root/comparison"
exec 8>"$root/comparison/lock"
flock -n 8
for variant in ${CASES:-compact wide no_replay no_damping};do
    name="$parent/comparison/$variant"
    here="$PWD/outputs/$name"
    mkdir -p "$here/student2"
    export TRAIN_REPLAY="$feedback/replay" PROGRAM_DIM=33 GOAL_DAMPING=true
    case $variant in
        compact) ;;
        wide) export PROGRAM_DIM=195 ;;
        no_replay) export TRAIN_REPLAY=off ;;
        no_damping) export GOAL_DAMPING=false ;;
        *) echo "Unknown variant $variant" >&2; exit 1 ;;
    esac
    for stage in teacher student1;do
        test -s "$root/$stage/final.pt"
        if ! test -e "$here/$stage";then ln -s "$root/$stage" "$here/$stage";fi
        [[ "$here/$stage" -ef "$root/$stage" ]]
    done
    if [[ $PROGRAM_DIM == 195 ]];then
        if ! test -s "$here/student2/final.pt";then
            python scripts/expand_command.py "$s2" "$here/student2/final.pt"
        fi
        python scripts/width_check.py "$s2" "$here/student2/final.pt" "$feedback/matched" "$here/parity.json"
    else
        if ! test -s "$here/student2/final.pt"; then ln -s "$s2" "$here/student2/final.pt"; fi
        [[ "$here/student2/final.pt" -ef "$s2" ]]
    fi
    echo "$(date -Is) $name | $PROGRAM_DIM | replay=$TRAIN_REPLAY | $S3_UPDATES updates"
    bash scripts/physical.sh "$name"
    if [[ ${COLLECT:-1} == 1 ]];then
        MEASURE_CARDS="$CARDS" bash scripts/calibrate.sh program "$here/student3/final.pt" "$here/test" collect
        python scripts/adherence.py "$here/test/matched" --actor program
        for d in factor matched;do
            python scripts/diagnose.py "$here/test/$d" --actor program
        done
    fi
    echo "$(date -Is) done $name"
done
