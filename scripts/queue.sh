#!/bin/bash
# One long pipeline on one group of cards. Respect older queues and preserve existing checkpoints.
set -eo pipefail
source "$(dirname "$0")/env.sh"
export CARDS=${CARDS:-0,1,2,3}
tag=${1:-program01}
exec 7>"outputs/$tag.queue.lock"
flock -n 7
# Existing teacher queue runs a native audit before releasing cards.
echo "$(date -Is) waiting for smoke checkpoints and GPUs $CARDS"
while [[ ! -s outputs/smoke/student3/final.pt ]] || tmux has-session -t =teacher24_E0 2>/dev/null ||
 ! nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$CARDS"|awk '$1<29000{bad=1} END{exit(NR!=4||bad)}' ||
 [[ $(df --output=avail -k .|tail -1) -lt 1800000 ]]; do sleep 45;done
# Trial sizes use separate directories. Increase only if 4 ranks finish a full update.
chosen=4096
for n in 4096 6144 8192;do
 echo "$(date -Is) dry run $n"
 if NENV=$n FRAMES=$((n*4*32*3)) STOP_AFTER=teacher bash scripts/stages.sh "${tag}_probe$n";then
   chosen=$n
 else
   log=outputs/${tag}_probe$n/teacher/run.log
   grep -Eiq 'out of memory|OutOfMemoryError|cudaErrorMemoryAllocation' "$log" || exit 1
   if [[ $n == 4096 ]];then exit 1;fi
   break
 fi
done
# Preserve >=1900 PPO updates and the baseline optimizer batch for the long run.
# Larger probes are throughput diagnostics, not automatic changes to optimizer dynamics.
export NENV=${LONG_NENV:-4096}
if (( NENV > chosen ));then NENV=$chosen; fi
echo "$(date -Is) largest passed=$chosen long run=$NENV"
export TRAIN_REPLAY="$PWD/outputs/support01"
if [[ ! -s $TRAIN_REPLAY/feedback.npz ]];then export TRAIN_REPLAY=off;fi
STOP_AFTER=teacher bash scripts/stages.sh "$tag"
CARD=${CARDS%%,*} bash scripts/check_teacher.sh outputs/$tag/teacher/final.pt outputs/$tag/native >outputs/$tag/native.log 2>&1
cat "outputs/$tag/native/report.json"
bash scripts/stages.sh "$tag"
export CARD=${CARDS%%,*} POLICY="$PWD/outputs/$tag/student3/final.pt"
mkdir -p "outputs/$tag/transfer"
cp outputs/support01/pool.npz "outputs/$tag/transfer/"
bash scripts/evaluate.sh "outputs/$tag/transfer" program >"outputs/$tag/transfer/eval.log" 2>&1
cp outputs/support01/{support,flow}.pt "outputs/$tag/transfer/"
python scripts/select_mode.py "outputs/$tag/transfer" --actor program
if [[ -s outputs/$tag/transfer/program_feedback.npz ]];then
  bash scripts/refine.sh "outputs/$tag/transfer" "outputs/$tag/refined" program
fi
