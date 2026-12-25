#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
d="outputs/eval/${1:?eval tag}"
export MUJOCO_EGL_DEVICE_ID=${2:-0} OMP_NUM_THREADS=2
python scripts/phase_audit.py "$d"
python scripts/native_tasks.py "$d"
python scripts/grasp_audit.py "$d"
python scripts/surface_audit.py "$d"
python scripts/experiment_film.py native "$1" "$d/native.trace.npz" --scope v00 --step 5
# The last of the two formal runs creates the combined report, even when the
# main teacher is below the student gate. Never pair intermediate weights.
if [[ "$1" == ref_main || "$1" == ref_control ]];then
  a=outputs/eval/ref_control
  b=outputs/eval/ref_main
  out=outputs/eval/ref_pair
  mkdir -p "$out"
  exec 8>"$out/pair.lock"
  flock 8
  touch "$d/.scored"
  if [[ -e $a/.scored && -e $b/.scored && ! -e "$out/.complete" ]]; then
    python scripts/final_pair.py "$a" "$b" "$out"
    python scripts/experiment_film.py native reference_final "$a/native.trace.npz" "$b/native.trace.npz" --scope v00 --step 5
    touch "$out/.complete"
  fi
fi
