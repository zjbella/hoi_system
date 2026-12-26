#!/bin/bash
# Frozen 3BC. Shared selector for all generators.
set -eo pipefail
cd "$(dirname "$0")/.."
export HOI_PHYSICS=weave PROGRAM_DIM=21 TRAIN_REPLAY=off CARD=${CARD:-4}
unset LOOP_EVAL TEACHER_SAMPLER ALIGNED_NATIVE EXPORTED_ACTOR COLLECT_CLIPS RECORD
source scripts/env.sh
root=${1:-outputs/cycle26}
base=outputs/pilot_v2
mkdir -p "$root"
exec 8>"$root/cycle.lock"
flock -n 8
actor=$(realpath -e ../hoi_bank/outputs/extend_bc_wrist/final.pt)
test "$(sha256sum "$actor") wrist 21 weave" = "$(cat "$base/identity")"
if [[ -f "$root/identity" ]]; then
  cmp "$base/identity" "$root/identity"
else
  cp "$base/identity" "$root/identity"
fi
if [[ -f "$root/test/precommit.sha256" && ! -s "$root/train/wrist.npz" ]];then
  echo "Missing training labels. Use a fresh run directory." >&2; exit 1
fi
case "${2:-all}" in
collect|all)
if [[ ! -s "$root/train/pool.npz" ]]; then
  PYTHONPATH="$PWD/scripts:$PYTHONPATH" python - "$root" "$base" <<'PY'
import sys,torch
from pathlib import Path
from fresh import prepare
torch.set_num_threads(4)
root,base=map(Path,sys.argv[1:])
prepare(root/'train',base/'refreshed',base/'factor',seed=261226,k=8,variant="curriculum")
PY
fi
if [[ ! -s "$root/train/wrist.npz" ]];then
  COLLECT_CLIPS=1 bash scripts/evaluate.sh "$root/train" wrist >"$root/train/run.log" 2>&1
fi
test ! -s "$root/train/wrist_physics_errors.log"
[[ "${2:-all}" != collect ]] || exit 0
;;
update) test -s "$root/train/wrist.npz";;
*) echo 'Choose collect, update or all.' >&2; exit 2;;
esac
if ! test -s "$root/test/precommit.sha256";then python scripts/feedback_cycle.py "$root";fi
(cd "$root/test" && sha256sum -c precommit.sha256)
if ! test -s "$root/test/wrist.npz";then
  RECORD=film bash scripts/evaluate.sh "$root/test" wrist > "$root/test/run.log" 2>&1
fi
test ! -s "$root/test/wrist_physics_errors.log"
python scripts/feedback_result.py "$root"
