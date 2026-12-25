#!/bin/bash
# Single main route. Existing final checkpoints and calibrated trials are reused.
set -eo pipefail
cd "$(dirname "$0")/.."
tag=${1:-physics33}
case "$tag" in *[!a-zA-Z0-9_-]*|"") echo 'Use a short project tag.' >&2; exit 1;;esac
export CARDS=${CARDS:-4,5,6,7} MEASURE_CARDS=${MEASURE_CARDS:-${CARDS:-4,5,6,7}}
export NENV=${NENV:-8192} PROGRAM_DIM=33 TRACK_TASK=G1HoiObjTrackOpposition
export HOI_PHYSICS=weave FRESH_FEEDBACK=1
export CARD=${MEASURE_CARDS%%,*}
unset STOP_AFTER LOOP_EVAL LOOP_RESULT AA_RUN_STATE_DIR FIDELITY FIDELITY_STEPS TEACHER_SAMPLER TRAIN_REPLAY
bash scripts/setup.sh
source scripts/env.sh
root="$PWD/outputs/$tag"
mkdir -p "$root" outputs/films
exec 3>"$root/paper.lock"
flock -n 3
if ! test -s outputs/body.pt;then python scripts/fit_body_score.py;fi
if ! test -s "$root/student3/final.pt";then bash scripts/physical.sh "$tag";fi
for name in teacher student1 student2 student3;do
 test -s "$root/$name/final.pt"
 python scripts/curve.py "$root/$name"
done
test -s "$root/stage2_feedback/replay/feedback.npz"
if ! test -s "$root/teacher_native/report.json";then
 RECORD=all bash scripts/check_teacher.sh "$root/teacher/final.pt" "$root/teacher_native"
fi
python scripts/grasp_audit.py "$root/teacher_native"
python scripts/native_tasks.py "$root/teacher_native"
python scripts/hand_breakdown.py "$root/teacher_native"
bash scripts/audit_student.sh student1 "$root/student1/final.pt" "$root/audit1"
bash scripts/measure.sh student2 "$root/student2/final.pt" "$root/stage2_feedback"
bash scripts/measure.sh program "$root/student3/final.pt" "$root/final_loop"
python scripts/paper_tables.py "$root/stage2_feedback" student2 "$root/tables/student2.md"
python scripts/paper_tables.py "$root/final_loop" program "$root/tables/student3.md"
if ! test -s "$root/external/program.trace.npz";then
  bash scripts/play_task.sh "$root/final_loop" "$root/final_loop/free/input.npz" "$root/external"
fi
if [[ ${FILMS:-1} == 1 ]];then bash scripts/record.sh "$tag";python scripts/review.py outputs/films;fi
echo "$(date -Is) primary run complete, $root"
