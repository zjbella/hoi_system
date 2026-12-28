#!/bin/bash
# Queue a separate palm-only distillation lineage behind Grip's final review.
set -eo pipefail
source "$(dirname "$0")/env.sh"
export TAG=${TAG:-palm28} PALM27=1 CARDS=${CARDS:-0,1,2,3} NENV=${NENV:-4096}
unset UPDATES FIDELITY CANDIDATE_BANK ALIGNED_NATIVE HOI_CONFIG_ONLY
d="outputs/$TAG"
mkdir -p "$d"
exec 9>"$d/chain.lock"
flock -n 9
trap 'rc=$?;echo "$rc" >"$d/chain.exit"' EXIT
wait_for_run(){
    local path=$1 session=$2
    until test -s "$path";do
        if ! tmux has-session -t "=$session" 2>/dev/null;then
            test -s "$path" || { echo "Missing status $path after $session exited";return 1; }
        fi
        sleep 15
    done
    test "$(cat "$path")" = 0 || { echo "Prior job failed: $path";return 1; }
}
echo "$(date -Is) waiting for Palm27 transfer validation and the final Grip checkpoint"
wait_for_run outputs/palm27_check/check.exit palm27_check
grip=${GRIP_RUN:-grip_contact28}
wait_for_run "outputs/$grip/job.exit" "$grip"
parent=outputs/$grip/teacher/final.pt
test -s "$parent"
test -s "outputs/eval/${grip}_final/thumb.json"
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 python scripts/grip_review.py "outputs/eval/${grip}_final"
for stage in student1 student2 student3;do
    echo "$(date -Is) starting $stage with $CARDS, $NENV per rank"
    sha256sum "$parent"
    if [[ -f "$d/$stage.parent" ]];then
        sha256sum -c "$d/$stage.parent"
        test "$(cut -d" " -f1 "$d/$stage.parent")" = "$(sha256sum "$parent" | cut -d" " -f1)"
    else
        test ! -e "$d/$stage/final.pt" || { echo "Unverified prior student";exit 1; }
        sha256sum "$parent" >"$d/$stage.parent"
    fi
    if ! test -s "$d/$stage/final.pt";then
        bash scripts/distill28.sh "$stage" "$parent" >"$d/$stage.log" 2>&1 || {
            rc=$?;echo "$rc" >"$d/$stage.exit";tail -25 "$d/$stage.log";exit "$rc"
        }
    fi
    parent=$d/$stage/final.pt
    test -s "$parent"
    echo 0 >"$d/$stage.exit"
    echo "$(date -Is) finished $stage"
done
sha256sum "$parent"
