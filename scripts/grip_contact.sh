#!/bin/bash
# Reproduce Grip's matched 600-update schedule, changing only the closure window.
set -eo pipefail
source "$(dirname "$0")/env.sh"
tag=${TAG:-grip_contact28}
d=outputs/$tag
mkdir -p "$d"
exec 9>"$d/run.lock"
flock -n 9
trap 'rc=$?;echo "$rc" >"$d/job.exit"' EXIT
if [[ ${WAIT_GRIP:-0} == 1 ]];then
    echo "$(date -Is) queued behind original grip28 training and native review"
    while tmux has-session -t =grip28 2>/dev/null;do sleep 12;done
fi
unset HOI_CONFIG_ONLY WARM_RSI POSTURE_COEF DIGIT_COEF CONTACT_RSI LOOP_EVAL TEACHER_SAMPLER STOP_AFTER FRAMES CANDIDATE_BANK
export ARCHIVE=rollout CARDS=${CARDS:-0,1,2,3} NENV=${NENV:-4096} TEACHER_UPDATES=${UPDATES:-600}
export FLAT_DISTILL=1 HOI_PHYSICS=weave ALIGNED_NATIVE=1 TRAIN_REPLAY=off FRESH_FEEDBACK=0
export HOI_ARCHIVE=$(realpath -e ../weave24/newrl/data/weave/smalltable_rollout.npz)
export HOI_ROLLOUT_DIR="$PWD/outputs/rollout4/inputs"
export GRIP_PARENT="$PWD/outputs/distill28/teacher/final.pt"
echo "$(date -Is) start $tag $CARDS $NENV per rank, $TEACHER_UPDATES updates"
sha256sum "$GRIP_PARENT" >"$d/parent.sha256"
git rev-parse HEAD >"$d/code_revision.txt"
bash scripts/raw_teacher.sh "$tag" >"$d/train.log" 2>&1
test -s "$d/teacher/final.pt"
echo 0 >"$d/exit"
if [[ ${TRAIN_ONLY:-0} == 1 ]];then exit 0;fi
unset GRIP_PARENT CARDS
export CARD=${REVIEW_CARD:-2}
evaldir="outputs/eval/${tag}_final"
bash scripts/raw_teacher.sh "${tag}_final" "$d/teacher/final.pt" >"$d/review.log" 2>&1
CUDA_VISIBLE_DEVICES="" python scripts/thumb_side.py "$evaldir/native.trace.npz" "$evaldir" >>"$d/review.log" 2>&1
echo 0 >"$d/review.exit"
echo "$(date -Is) complete"
