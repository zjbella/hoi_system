#!/bin/bash
# Reproducible primary recipe. Never import successful requests measured with legacy inertia.
set -eo pipefail
cd "$(dirname "$0")/.."
tag=${1:-physics33}
export CARDS=${CARDS:-4,5,6,7} NENV=${NENV:-8192}
export PROGRAM_DIM=${PROGRAM_DIM:-33} HOI_PHYSICS=${HOI_PHYSICS:-weave}
export TRACK_TASK=${TRACK_TASK:-G1HoiObjTrackOpposition}
export TRAIN_REPLAY=${TRAIN_REPLAY:-"$PWD/outputs/$tag/replay"}
export FRESH_FEEDBACK=${FRESH_FEEDBACK:-1}
mkdir -p "outputs/$tag"
echo "Profile $HOI_PHYSICS. Teacher $TRACK_TASK. Request $PROGRAM_DIM."
git rev-parse HEAD >"outputs/$tag/launch.git"
bash scripts/full.sh "$tag"
