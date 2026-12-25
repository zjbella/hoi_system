#!/bin/bash
# One recipe, using the validated schedule for the raw teacher and all students.
set -eo pipefail
cd "$(dirname "$0")/.."
tag=${1:?run tag}
export ALIGNED_NATIVE=1 TRACK_TASK=G1HoiObjTrackNative TEACHER_SYM_L2=0
export PROGRAM_DIM=33 HOI_PHYSICS=weave TRAIN_REPLAY=off FRESH_FEEDBACK=0
export CARDS=${CARDS:-2} NENV=${NENV:-8192} TEACHER_UPDATES=${TEACHER_UPDATES:-3200}
export S1_UPDATES=${S1_UPDATES:-600} S2_UPDATES=${S2_UPDATES:-1600} S3_UPDATES=${S3_UPDATES:-1600}
unset WARM_RSI POSTURE_COEF DIGIT_COEF CONTACT_RSI
d=outputs/$tag
mkdir -p "$d"
if [[ ${SMOKE:-0} == 1 ]]; then
  [[ $tag == smoke_* && $NENV -le 512 ]] || exit 2
  export TEACHER_UPDATES=3 S1_UPDATES=3 S2_UPDATES=3 S3_UPDATES=3
  exec bash scripts/physical.sh "$tag"
fi
touch "$d/.require_teacher_pass"
if [[ ! -s $d/teacher/final.pt ]]; then
  STOP_AFTER=teacher bash scripts/physical.sh "$tag"
fi
if [[ ! -s $d/teacher.accepted.sha256 ]]; then
  (source scripts/env.sh;python scripts/sample_audit.py "$d/teacher")
  ck=$d/teacher/final.pt
  dir=outputs/eval/$tag
  mkdir -p "$dir"
  CARD=${CARDS%%,*} RECORD=all bash scripts/check_teacher.sh "$ck" "$dir" >"$dir/rollout.log" 2>&1
  bash scripts/score_native.sh "$tag" "${CARDS%%,*}" >"$dir/measure.log" 2>&1
  (source scripts/env.sh; python scripts/teacher_gate.py "$tag")
fi
(cd "$d" && sha256sum -c teacher.accepted.sha256)
bash scripts/full.sh "$tag"
CARD=${CARDS%%,*} bash scripts/stage_replay.sh "$tag"
