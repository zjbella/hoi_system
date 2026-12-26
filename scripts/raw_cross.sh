#!/bin/bash
# Launch once alongside the two named training sessions. Final weights only.
set -eo pipefail
source "$(dirname "$0")/env.sh"
out=outputs/eval/raw26_matrix
mkdir -p "$out"
exec 9>"$out/lock"
flock -n 9
if [[ -e "$out/done" ]]; then echo "Final matrix already complete"; exit 0; fi
while tmux has-session -t '=raw_teacher26' 2>/dev/null || tmux has-session -t '=rollout_teacher26' 2>/dev/null; do
  sleep 60
done
for tag in raw26 roll26; do
  ck=$(realpath -e "outputs/$tag/teacher/final.pt")
  test -s "$ck" && test "$(basename "$ck")" = checkpoint_final.pt || exit 1
  sha256sum "$ck"
done > "$out/weights.new"
if [[ -e "$out/weights" ]]; then cmp "$out/weights.new" "$out/weights"; fi
mv "$out/weights.new" "$out/weights"
replay() {
  local tag=$1 archive=$2 key=$3 log="$out/$3.log"
  if [[ ! -s outputs/eval/$key/native.trace.npz || ! -s outputs/eval/$key/alignment_runtime.npz || ! -s outputs/eval/$key/report.json ]];then
    ARCHIVE="$archive" CARD="${CARD:-0}" bash scripts/raw_teacher.sh "$key" "outputs/$tag/teacher/final.pt" >"$log" 2>&1
  fi
  python scripts/reach_breakdown.py "$key"
}
replay raw26 source raw26
replay roll26 rollout roll26
replay raw26 rollout raw26_on_rollout
replay roll26 source roll26_on_source
python - "$out" <<'PY'
import json,sys,csv
from pathlib import Path
out=Path(sys.argv[1])
combined={}
rows=[]
for k in ("raw26","roll26_on_source","raw26_on_rollout","roll26"):
    d=out.parent/k
    combined.update(json.loads((d/'reach.json').read_text()))
    assert combined[k]['n']==75
    with (d/'reach.csv').open() as f: rows.extend(csv.DictReader(f))
(out/'reach.json').write_text(json.dumps(combined,indent=2))
with (out/'reach.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
    w.writeheader()
    w.writerows(rows)
PY
export OMP_NUM_THREADS=2 MUJOCO_EGL_DEVICE_ID=${CARD:-0}
for archive in source rollout; do
  for i in {0..4}; do
    python scripts/hand_recording.py "$i" --archive "$archive"
  done
done
python scripts/review.py outputs/films
touch "$out/done"
