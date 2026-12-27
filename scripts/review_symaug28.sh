#!/bin/bash
# A read-only follower. Never launches a student or changes an in-progress policy.
set -eo pipefail
source "$(dirname "$0")/env.sh"
export HOI_ARCHIVE=$(realpath -e ../weave24/newrl/data/weave/smalltable_rollout.npz)
export HOI_ROLLOUT_DIR="$PWD/outputs/rollout4/inputs"
export CARD=5 ARCHIVE=rollout HOI_PHYSICS=weave ALIGNED_NATIVE=1 TRAIN_REPLAY=off FRESH_FEEDBACK=0 RECORD=all
unset CARDS HOI_CONFIG_ONLY WARM_RSI POSTURE_COEF DIGIT_COEF CONTACT_RSI LOOP_EVAL TEACHER_SAMPLER STOP_AFTER FRAMES CANDIDATE_BANK
d=outputs/symaug28
until [[ -s "$d/exit" ]];do
  tmux has-session -t '=symaug28' || { test -s "$d/exit" || exit 1; }
  sleep 30
done
test "$(cat "$d/exit")" = 0
test -s "$d/teacher/final.pt"
tag=symaug28_final
bash scripts/raw_teacher.sh "$tag" "$PWD/$d/teacher/final.pt"
CUDA_VISIBLE_DEVICES='' python scripts/thumb_side.py "outputs/eval/$tag/native.trace.npz" "outputs/eval/$tag"
