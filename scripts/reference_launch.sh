#!/bin/bash
# A GPU must be idle before the full 8192-environment allocation.
set -eo pipefail
cd "$(dirname "$0")/.."
method=${1:?aligned or control}
tag=${2:?fresh tag}
export CARD=${CARD:?choose one card}
export NENV=8192 TEACHER_UPDATES=3200
export CARDS=$CARD
while [[ -n ${WAIT_FOR:-} ]] && tmux has-session -t "=$WAIT_FOR" 2>/dev/null;do sleep 10;done
if [[ -n ${PREFLIGHT:-} ]]; then
  (source scripts/env.sh
   python - "outputs/eval/$PREFLIGHT" <<'PY'
import json,csv,sys
from pathlib import Path
base=Path(sys.argv[1])
summary=json.loads((base/'phase.json').read_text())['all']
assert summary['n']==210 and not any(summary[k] for k in ('labels_bad','phase_bad','id_bad'))
for k in ('joint_max_rad','tip_max_m','root_dv','root_dw','joint_dv','obj_m','obj_rad','object_dv','object_dw','goal_m','goal_rad'):
    assert summary[k][1]<1e-4,(k,summary[k])
assert all(x['horizon']==x['goal'] for x in csv.DictReader((base/'phase.csv').open()))
print("Reference alignment validated",base)
PY
  )
fi
while true;do
  used=$(nvidia-smi -i "$CARD" --query-gpu=memory.used --format=csv,noheader,nounits)
  if ((used < 300));then break;fi
  echo "$(date -Is) GPU $CARD has $used MiB in use. Waiting for an idle card."
  sleep 30
done
case "$method" in
  aligned) exec bash scripts/aligned.sh "$tag";;
  control)
    bash scripts/native_control.sh "$tag" >"outputs/$tag.log" 2>&1
    (source scripts/env.sh;python scripts/sample_audit.py "outputs/$tag/teacher")
    bash scripts/native_control.sh "$tag" "outputs/$tag/teacher/final.pt" >"outputs/eval/$tag.log" 2>&1
    bash scripts/score_native.sh "$tag" "$CARD" >>"outputs/eval/$tag.log" 2>&1;;
  *) exit 2;;
esac
