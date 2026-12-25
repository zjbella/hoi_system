#!/bin/bash
# One-shot k=8 inference, followed by physical execution of the top choice only.
# Input is an external batch of current states and goal poses.
set -eo pipefail
source "$(dirname "$0")/env.sh"
root=$(realpath -e "${1:?physical calibration folder}")
input=$(realpath -e "${2:?current states and target poses in NPZ}")
out=$(realpath -m "${3:?new roll-out directory}")
if [[ -e "$out/pool.npz" ]];then echo "Use a fresh output directory." >&2;exit 2;fi
mkdir -p "$out"
export HOI_PHYSICS=weave TRAIN_REPLAY=off EXPORTED_ACTOR="$root/controller"
test -f "$EXPORTED_ACTOR/actor.pt"
export POLICY=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["controller"])' "$EXPORTED_ACTOR/contract.json")
export PROGRAM_DIM=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["inputs"]["mode"])' "$EXPORTED_ACTOR/contract.json")
python scripts/generate.py "$input" "$root/refreshed" "$out" --k 8 --seed "${SEED:-6516}"
sha256sum "$out/pool.npz" > "$out/precommit.sha256"
RECORD=all bash scripts/evaluate.sh "$out" program > "$out/play.log" 2>&1
sha256sum -c "$out/precommit.sha256"
python - "$out" <<'PY'
import numpy as np,sys
from pathlib import Path
d=Path(sys.argv[1])
p=np.load(d/"pool.npz")
y=np.load(d/"program.npz")
assert str(y["applied_actor"])=="torchscript"
assert len(p["host"])==len(y["host"]) and np.max(p["lane"])==0
print("Top-1 physical tests",len(y["host"]))
for k in ("contact","settled_request","joint","stable","supported_lift","end_supported","end_stable","fall"):
 print(k,int(y[k].sum()))
PY
