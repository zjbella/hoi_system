#!/bin/bash
# Recollect physical evidence separately for each actor. The runner refuses
# to reuse physical labels after any change of checkpoint or contact width.
set -eo pipefail
cd "$(dirname "$0")/.."
actor=${1:?student2, program, or wrist}
checkpoint=$(realpath -e "${2:?policy}")
d=$(realpath -m "${3:?independent output directory}")
action=${4:-feedback}
source scripts/env.sh
export POLICY="$checkpoint" HOI_PHYSICS=weave PROGRAM_DIM=${PROGRAM_DIM:-33}
unset AA_RUN_STATE_DIR LOOP_EVAL LOOP_RESULT EVENT_EVAL TEACHER_SAMPLER FIDELITY_STEPS
export TRAIN_REPLAY=off
mkdir -p "$d"
exec 7>"$d/calibration.lock"
flock -n 7
IFS=, read -ra cards <<<"${MEASURE_CARDS:-${CARD:-1}}"
test ${#cards[@]} -gt 0
sig="$(sha256sum "$checkpoint") $actor $PROGRAM_DIM $HOI_PHYSICS"
if [[ -s "$d/identity" && $(cat "$d/identity") != "$sig" ]]; then
 echo 'Use a different folder for each policy and environment.' >&2; exit 1
fi
echo "$sig" >"$d/identity"
logstage(){ echo "$(date -Is) $actor $*"; }
if ! test -s outputs/support01/pool.npz; then
 CUDA_VISIBLE_DEVICES=${cards[0]} python scripts/propose.py outputs/support01 --support --independent
fi
if ! test -s outputs/factor/pool.npz; then python scripts/campaign.py outputs/factor; fi
if ! test -s outputs/matched/pool.npz; then python scripts/matched.py outputs/matched --reference-clock; fi
function link_pool() {
  mkdir -p "$d/$1"
  if ! test -e "$d/$1/pool.npz"; then ln -s "$(realpath "$2/pool.npz")" "$d/$1/pool.npz";fi
  [[ "$d/$1/pool.npz" -ef "$2/pool.npz" ]]
}
function play_group() {
  local group=$1 card=$2 record=$3 collect=$4
  if [[ -s "$d/$group/$actor.npz" && -f "$d/$group/${actor}_physics_errors.log" && ! -s "$d/$group/${actor}_physics_errors.log" ]];then
    if [[ "$collect" == 0 || -s "$d/$group/$actor.motions.npz" ]];then return 0;fi
  fi
  logstage "start $group on GPU $card"
  local verify=0
  if [[ $group == matched && ( $actor == student2 || $actor == program ) ]];then verify=1; fi
  EXPLAIN_ACTOR=$verify CHECK_CONTROLLER=$verify CARD="$card" RECORD="$record" COLLECT_CLIPS="$collect" bash scripts/evaluate.sh "$d/$group" "$actor" > "$d/$group/$actor.log" 2>&1
  test -s "$d/$group/$actor.npz"
  test ! -s "$d/$group/${actor}_physics_errors.log"
  logstage "finished $group"
}
link_pool factor outputs/factor
link_pool support outputs/support01
link_pool matched outputs/matched
# Collecting the fixed-mode cohort takes the longest. Spread independent groups
# over the released training cards. A single-card launch is also supported.
if (( ${#cards[@]} > 1 ));then
  play_group factor "${cards[0]}" nominal 1 & p1=$!
  play_group support "${cards[1]}" '' 0 & p2=$!
  if (( ${#cards[@]} >= 3 ));then play_group matched "${cards[2]}" test 0;wait "$p2"; else wait "$p2";play_group matched "${cards[1]}" test 0;fi
  wait "$p1"
else
  play_group factor "${cards[0]}" nominal 1
  play_group support "${cards[0]}" '' 0
  play_group matched "${cards[0]}" test 0
fi
logstage 'physical feedback collected'
if [[ $action == collect ]];then exit 0;fi
# Keep success/failure for the critic. Only train-split transport events are
# allowed in the flow. Use request trajectories to avoid imitating action errors.
if [[ ! -s $d/model/scores.json ]];then
 python scripts/outcomes.py "$d/model" "$d/factor" "$d/support" --actor "$actor" >"$d/outcomes.log"
fi
if [[ ! -s $d/model/response_flow.pt ]];then
 python scripts/effect_flow.py "$d/model" "$d/factor" "$d/support" --actor "$actor" --target request
fi
if [[ ! -s $d/executed/response_flow.pt ]];then
 python scripts/effect_flow.py "$d/executed" "$d/factor" --actor "$actor" --target executed
fi
for model in effects blind score; do
 if ! test -f "$d/executed/$model.pt";then ln -s "../model/$model.pt" "$d/executed/$model.pt";fi
done
logstage 'fit response and command flows'
if [[ $action == feedback ]];then
 if [[ ! -s $d/fresh/pool.npz ]];then
   variant=curriculum
   if [[ "$actor" == wrist ]];then variant=oblique;fi
   python scripts/fresh.py "$d/fresh" "$d/model" "$d/factor" --variant "$variant"
 fi
 play_group fresh "${cards[0]}" '' 1
 if [[ ! -s $d/replay/feedback.npz ]];then
  python scripts/accept.py "$d/fresh" "$d/replay" --actor "$actor"
 fi
 logstage 'accepted requests ready for on-policy PPO'
elif [[ $action == trial ]];then
 test -s "$d/fresh/$actor.npz"
 bash scripts/refit.sh "$actor" "$d"
 for trial in transfer oblique coverage;do
  if ! test -s "$d/$trial/pool.npz";then
   seed=861; scope=all
   if [[ $trial == oblique ]];then seed=5753;fi
   if [[ $trial == coverage ]];then seed=49217;scope=test;fi
   python scripts/trial.py "$d/$trial" "$d/model" "$d/factor" --actor "$actor" --variant "$trial" --scope "$scope" --seed "$seed" --refresh "$d/refreshed"
  fi
  play_group "$trial" "${cards[0]}" film 0
  python scripts/trial_report.py "$d/$trial" --actor "$actor"
 done
 logstage 'precommitted transfer trials complete'
else
 echo "Unknown action $action" >&2;exit 1
fi
