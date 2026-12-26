#!/bin/bash
# Only selected requests cross the simulator boundary. Input needs no example IDs.
set -eo pipefail
source scripts/env.sh
root=$(realpath -e "$1")
state=$(realpath -e "$2")
out=$(realpath -m "$3")
if test -e "$out/pool.npz";then echo "Use a fresh directory";exit 2;fi
export PROGRAM_DIM=21 HOI_PHYSICS=weave TRAIN_REPLAY=off
unset EXPORTED_ACTOR ALIGNED_NATIVE LOOP_EVAL TEACHER_SAMPLER COLLECT_CLIPS
actor=$(realpath -e ../hoi_bank/outputs/extend_bc_wrist/final.pt)
test "$(sha256sum "$actor") wrist 21 weave" = "$(cat "$root/identity")"
python - "$root" <<'PY'
import json, sys, hashlib
from pathlib import Path
root=Path(sys.argv[1])
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
m=json.loads((root/'updated/training.json').read_text())
assert digest(root/'updated/effects.pt') == m['selector']
assert (root/'identity').read_text().split()[0]==m['actor']
PY
python scripts/generate.py "$state" "$root/updated" "$out" --k 8 --seed "${SEED:-812608}"
sha256sum "$out/pool.npz" > "$out/selection.sha256"
if [[ -n "${CHECK_CHOICE:-}" ]];then
 python - "$out" "$CHECK_CHOICE" <<'PY'
import numpy as np,sys
from pathlib import Path
a,b=map(Path,sys.argv[1:])
p=np.load(a/'pool.npz')
z=np.load(b/'pool.npz')
pick=np.load(b/'decisions.npz')['pick'][:,2]
ids=np.arange(len(z['case'])).reshape(len(pick),-1)
sel=ids[np.arange(len(pick)),pick]
for k in ('arm','center','clip','detail','goal','quat','clock','task','mass_ratio'):
    np.testing.assert_allclose(p[k],z[k][sel],atol=1e-5,rtol=1e-5,err_msg=k)
print('Verified online commands against precommitted selections')
PY
fi
RECORD=all bash scripts/evaluate.sh "$out" wrist > "$out/play.log" 2>&1
sha256sum -c "$out/selection.sha256"
python - "$out" <<'PY'
import sys,numpy as np,json
from pathlib import Path
out=Path(sys.argv[1])
p=np.load(out/'pool.npz')
y=np.load(out/'wrist.npz')
assert len(p['host'])==len(y['host']) and (y["lane"]==0).all()
assert str(p["policy"])==str(y["checkpoint"]) and int(y["command_dim"])==21
assert str(y["physics"])=="weave" and (out/'wrist_physics_errors.log').stat().st_size==0
summary={k:int(y[k].sum()) for k in ('contact','goal','joint','settled_joint','supported_lift','stable','fall')}
summary.update(n=len(y['lane']),clean_hold=int((y['settled_joint']&y['aligned_stable']).sum()),
               clean_end=int((y['settled_joint']&y['aligned_end']).sum()))
print(summary)
(out/'play.json').write_text(json.dumps(summary,indent=2))
PY
