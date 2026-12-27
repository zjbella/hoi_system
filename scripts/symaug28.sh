#!/bin/bash
# Pure tracking. No warm start, mode bank, student or additional hand loss.
set -eo pipefail
source "$(dirname "$0")/env.sh"
export HOI_ARCHIVE=$(realpath -e ../weave24/newrl/data/weave/smalltable_rollout.npz)
export HOI_ROLLOUT_DIR="$PWD/outputs/rollout4/inputs"
export ARCHIVE=rollout CARDS=4,5,6,7 NENV=4096 TEACHER_UPDATES=1600 HOI_PHYSICS=weave ALIGNED_NATIVE=1 TRAIN_REPLAY=off FRESH_FEEDBACK=0
unset HOI_CONFIG_ONLY WARM_RSI POSTURE_COEF DIGIT_COEF CONTACT_RSI LOOP_EVAL TEACHER_SAMPLER STOP_AFTER FRAMES CANDIDATE_BANK
bash scripts/raw_teacher.sh symaug28
