#!/bin/bash
# End-to-end calibration of ONE immutable checkpoint. Set CARD for one GPU or
# MEASURE_CARDS for up to four. The normal path needs no historical checkpoints.
set -eo pipefail
cd "$(dirname "$0")/.."
actor=${1:?program, student2, or wrist}
ck=$(realpath -e "${2:?checkpoint}")
d=$(realpath -m "${3:?output directory}")
mkdir -p "$d/measure_logs"
exec 4>"$d/measurement.lock"
flock -n 4
export HOI_PHYSICS=weave PROGRAM_DIM=${PROGRAM_DIM:-33} TRAIN_REPLAY=off
export MEASURE_CARDS=${MEASURE_CARDS:-${CARD:-1}}
IFS=, read -ra devices <<<"$MEASURE_CARDS"
export CARD=${devices[0]}
n=${#devices[@]}
if [[ "$actor" == wrist && $PROGRAM_DIM != 21 ]];then echo "Legacy policy requires PROGRAM_DIM=21"; exit 1;fi
unset FRESH_FEEDBACK LOOP_EVAL LOOP_RESULT AA_RUN_STATE_DIR FIDELITY_STEPS TEACHER_SAMPLER
echo "$(date -Is) calibrate $actor with checkpoint $ck"
bash scripts/calibrate.sh "$actor" "$ck" "$d" feedback
bash scripts/refit.sh "$actor" "$d"
run_group() {
 local card=$1;shift
 for script in "$@";do
    echo "$(date -Is) start $script on $card"
    # A pre-flight calibration in study.sh only checks existing files. Require
    # all jobs to be launched after the unique calibration and refit above.
    CARD=$card MEASURE_CARDS=$card bash scripts/$script.sh "$actor" "$ck" "$d" > "$d/measure_logs/$script.log" 2>&1 || {
        tail -n 8 "$d/measure_logs/$script.log" >&2;return 1;
    }
    echo "$(date -Is) done $script on $card"
 done
}
# Serialize study and trial as both use the actor identity/calibration lock.
(
  set -e
  run_group "$CARD" study
  MEASURE_CARDS="$CARD" bash scripts/calibrate.sh "$actor" "$ck" "$d" trial
  source scripts/env.sh
  python scripts/forecast.py "$d" --actor "$actor" --groups factor transfer oblique coverage > "$d/forecast.log"
) > "$d/measure_logs/transfer.log" 2>&1 & pids=($!)
if (( n >= 2 ));then
  run_group "${devices[1]}" sources & pids+=("$!")
fi
if (( n >= 3 ));then
  run_group "${devices[2]}" free_trial stress & pids+=("$!")
fi
if (( n >= 4 ));then
  run_group "${devices[3]}" payload & pids+=("$!")
fi
result=0
for pid in "${pids[@]}";do wait "$pid" || result=1; done
if (( result ));then tail -n 8 "$d/measure_logs/transfer.log";exit 1;fi
if (( n == 1 ));then run_group "$CARD" sources;fi
if (( n < 3 ));then run_group "$CARD" free_trial stress;fi
if (( n < 4 ));then run_group "$CARD" payload;fi
for file in "transfer/${actor}_summary" "oblique/${actor}_summary" "coverage/${actor}_summary" "matched/${actor}_diagnosis" \
  "causal_transfer/${actor}_ablations" "sources_transfer/${actor}_ablations" \
   "forecast/transfer" "forecast/oblique" "free/summary" "stress/summary" "payload/summary";do
 test -s "$d/$file.json" || { echo "$file.json missing";exit 1; }
done
source scripts/env.sh
python scripts/support_estimate.py "$d" --actor "$actor" --report coverage transfer oblique
for cohort in transfer oblique coverage; do
  python scripts/contact_sensitivity.py "$d/$cohort" --actor "$actor"
  python scripts/consequences.py "$d/$cohort" --actor "$actor"
done
if [[ $actor != wrist ]];then
  python scripts/contact_sensitivity.py "$d/matched" --actor "$actor"
  python scripts/adherence.py "$d/matched" --actor "$actor"
fi
echo "$(date -Is) physical measurements complete for $actor"
