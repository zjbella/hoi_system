#!/bin/bash
# Offline reproduction. Requires archived smalltable physics feedback from the 3BC executor.
set -eo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
d=${1:-outputs/geom28}
test ! -e "$d" || { echo "Choose a new destination"; exit 2; }
mkdir -p "$d/base"
cp outputs/pilot_v2/refreshed/effects.pt "$d/base/"
ln -s "$(realpath -e outputs/cycle26/train)" "$d/train"
python scripts/effect_flow.py "$d/base" outputs/pilot_v2/{factor,support,fresh} --target request --steps 1400
PYTHONPATH=scripts:$PYTHONPATH python - "$d" <<'PY'
from feedback_cycle import fit,Path
import sys
root=Path(sys.argv[1])
fit(root/'base',root,steps=600)
PY
python tests/geometry_flow_test.py outputs/pilot_v2/refreshed "$d/base" "$d/updated"
python scripts/generate.py outputs/pilot_v2/free/input.npz "$d/updated" "$d/demo" --samples-only --k 8 --seed 6516
python scripts/generate.py outputs/pilot_v2/free/input.npz "$d/updated" "$d/demo" --k 8 --seed 6516
