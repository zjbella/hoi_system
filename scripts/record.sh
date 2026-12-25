#!/bin/bash
# Each video covers a fixed start set. No episodes are rejected by outcome.
set -eo pipefail
source "$(dirname "$0")/env.sh"
tag=${1:-physics33}
root="outputs/$tag"
s2="$root/stage2_feedback"
d="$root/final_loop"
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-${CARD:-1}}
step=${FILM_STEP:-2}
mkdir -p outputs/films
record(){
  local id=$1 script=$2
  shift 2
  local name="${tag}_$id"
  local f="outputs/films/$name"
  if ! [[ -s "$f.mp4" && -s "$f.json" ]];then
    echo "$(date -Is) filming $name"
    python "$script" "$name" "$@" --step "$step"
  fi
  test -s "$f.mp4" && test -s "$f.json"
}
for group in ${FILM_CASES:-teacher same_a same_b final source flow free changed switch generated transfer weights external}; do
 case $group in
  teacher)
    name="${tag}_teacher"
    if ! test -s "outputs/films/$name.json"; then
      python scripts/experiment_film.py native "$name" "$root/teacher_native/native.trace.npz" --scope v00 --step "$step"
    fi;;
  same_a|same_b)
    lane=0; if [[ "$group" == same_b ]]; then lane=1;fi
    record "$group" scripts/matched_film.py "$root/audit1/student1.trace.npz" "$s2/matched/student2.trace.npz" "$d/matched/program.trace.npz" --lane "$lane";;
  final) record "$group" scripts/matched_film.py "$d/matched/program.trace.npz";;
  flow) record "$group" scripts/trial_film.py "$d/coverage" --actor program --open-loop;;
  transfer) record "$group" scripts/trial_film.py "$d/coverage" --actor program --contacts;;
  source) record "$group" scripts/trial_film.py "$d/sources_transfer" --actor program --contacts --goals 1;;
  free) record "$group" scripts/free_film.py "$d/free" --mode selected;;
  external) record "$group" scripts/free_film.py "$root/external" --mode external;;
  switch) record "$group" scripts/free_film.py "$d/free" --mode fix_goal;;
  changed) record "$group" scripts/free_film.py "$d/free" --mode fix_mode;;
  generated) record "$group" scripts/free_film.py "$d/free" --mode generated;;
  weights) record "$group" scripts/payload_film.py "$d/payload";;
  *) echo "Unknown film case $group" >&2; exit 1;;
 esac
done
