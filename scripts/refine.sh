#!/bin/bash
# Paired refinement with fixed noise, training anchors, clocks, selector and actor.
set -eo pipefail
source "$(dirname "$0")/env.sh"
parent=${1:?initial support directory}
d=${2:?fresh refined directory}
actor=${3:-wrist}
mkdir -p "$d"
exec 8>"$d/lock"
flock -n 8
test -s "$parent/${actor}_score.pt"
if [[ ! -s $d/pool.npz ]];then
 CUDA_VISIBLE_DEVICES="$CARD" python scripts/propose.py "$d" --support --independent --parent "$parent" --feedback-actor "$actor" --seed 81 --steps 400
fi
python - "$parent" "$d" <<'PY'
import sys,numpy as np
a,b=[np.load(d+'/pool.npz') for d in sys.argv[1:]]
for k in ('host','lane','split','clock','goal','quat','frame','task'):
 np.testing.assert_array_equal(a[k],b[k])
for k in ('center','arm','path'):
 np.testing.assert_allclose(a[k][a['lane']<2],b[k][b['lane']<2],atol=1e-5)
print('paired controls matched',flush=True)
PY
if [[ ! -s $d/$actor.npz ]];then bash scripts/evaluate.sh "$d" "$actor" >"$d/eval.log" 2>&1;fi
python scripts/select_mode.py "$d" --actor "$actor" --frozen "$parent/${actor}_score.pt"
