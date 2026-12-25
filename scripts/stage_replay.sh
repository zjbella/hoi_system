#!/bin/bash
# Fixed A, B, duplicate A. Compare every predeclared dual-hand case.
set -eo pipefail
source "$(dirname "$0")/env.sh"
tag=${1:?trained tag}
export HOI_PHYSICS=weave PROGRAM_DIM=33 ALIGNED_NATIVE=1 RECORD=all
export MUJOCO_EGL_DEVICE_ID=${CARD:-2}
dir=outputs/eval/$tag/triples
python scripts/triples.py "$tag" build
for key in student1 student2 program;do
  stage=$key
  if [[ $key == program ]];then stage=student3;fi
  POLICY=outputs/$tag/$stage/final.pt bash scripts/evaluate.sh "$dir" "$key" >"$dir/$key.log" 2>&1
  python scripts/triples.py "$tag" "$key"
  python scripts/experiment_film.py compare "${tag}_${stage}" "$dir/$key.trace.npz" --step 5 --lanes 0 1 2 --titles A B A-repeat
done
