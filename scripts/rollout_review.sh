#!/bin/bash
# Invoked from rollout4.sh. Never blend the current 209 rows with historic 210-row pools.
set -eo pipefail
test -s "$HOI_ROLLOUT_DIR/triples.npz"
export RECORD=all
case "$1" in
  sym) tag=rollout4_sym; parent=outputs/rollout4/sym; export CARD=${CARD:-0};;
  distill) tag=rollout4_distill; parent=outputs/rollout4/chain; export CARD=${CARD:-4};;
  *) exit 2;;
esac
export GPU_IDS=$CARD MUJOCO_EGL_DEVICE_ID=$CARD
unset CARDS
d=outputs/eval/$tag
mkdir -p "$d"
test -s "$parent/teacher/final.pt"
if [[ $1 == distill ]];then test -s "$parent/student3/final.pt";fi
if [[ $1 == sym ]];then
  ARCHIVE=rollout bash scripts/raw_teacher.sh "$tag" "$parent/teacher/final.pt" >"$d/eval.log" 2>&1
else
  bash scripts/check_teacher.sh "$parent/teacher/final.pt" "$d" >"$d/eval.log" 2>&1
fi
python - "$d" "$HOI_ROLLOUT_DIR" <<'PY'
from pathlib import Path
import sys,numpy as np
d,b=map(Path,sys.argv[1:])
r=np.load(d/'alignment_runtime.npz')
z=np.load(b/'bank.npz')
e=np.load(d/'native.trace.npz')
np.testing.assert_array_equal(r['host'],np.arange(len(z['event'])))
np.testing.assert_array_equal(r['goal'],z['eval_goal'])
np.testing.assert_array_equal(e['clock'],z['event'])
assert not e['start_frame'].any()
PY
if [[ $1 == distill ]];then
  t="$d/triples"
  mkdir -p "$t"
  cp "$HOI_ROLLOUT_DIR/triples.npz" "$t/pool.npz"
  for key in student1 student2 program;do
    stage=$key
    if [[ $key == program ]];then stage=student3;fi
    test -s "$parent/$stage/final.pt"
    POLICY="$parent/$stage/final.pt" bash scripts/evaluate.sh "$t" "$key" >"$t/$key.log" 2>&1
    python scripts/triples.py "$tag" "$key"
  done
fi
python scripts/experiment_film.py native "$tag" "$d/native.trace.npz" --step 5
if [[ $1 == distill ]];then
  for key in student1 student2 program;do
    python scripts/experiment_film.py compare "${tag}_$key" "$t/$key.trace.npz" --step 5 --lanes 0 1 2 --titles A B A-repeat
  done
fi
python scripts/review.py outputs/films
touch "$d/complete"
