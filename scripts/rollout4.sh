#!/bin/bash
# Run one lane per tmux session. Inputs and active job paths never resolve via the legacy bank.
set -eo pipefail
source "$(dirname "$0")/env.sh"
export HOI_ARCHIVE=$(realpath -e ../weave24/newrl/data/weave/smalltable_rollout.npz)
export HOI_ROLLOUT_DIR="$PWD/outputs/rollout4/inputs"
export NENV=8192 TEACHER_UPDATES=800 S1_UPDATES=150 S2_UPDATES=400 S3_UPDATES=400
export ALIGNED_NATIVE=1 TRACK_TASK=G1HoiObjTrackNative TEACHER_SYM_L2=0
export PROGRAM_DIM=33 HOI_PHYSICS=weave TRAIN_REPLAY=off FRESH_FEEDBACK=0
unset HOI_CONFIG_ONLY WARM_RSI POSTURE_COEF DIGIT_COEF CONTACT_RSI LOOP_EVAL TEACHER_SAMPLER STOP_AFTER FRAMES CANDIDATE_BANK
mkdir -p outputs/rollout4
case "$1" in
prepare)
  if [[ -e "$HOI_ROLLOUT_DIR/bank.npz" ]];then echo "Refusing to replace in-use data";exit 2;fi
  python scripts/rollout_bank.py
  python scripts/reference_pairs.py
  python scripts/fit_body_score.py
  python scripts/rollout_triples.py
  ;;
sym)
  export ARCHIVE=rollout CARDS=0,1,2,3
  bash scripts/raw_teacher.sh rollout4/sym
  ;;
configs)
  export CARDS=4,5,6,7 HOI_CONFIG_ONLY=1 CUDA_VISIBLE_DEVICES=""
  bash scripts/full.sh rollout4/configs
  ;;
distill)
  export CARDS=4,5,6,7
  test -s "$HOI_ROLLOUT_DIR/body.pt"
  bash scripts/full.sh rollout4/chain
  ;;
review_sym|review_distill)
  bash scripts/rollout_review.sh "${1#review_}"
  ;;
*) echo "Select prepare, sym, distill, review_sym or review_distill";exit 2;;
esac
