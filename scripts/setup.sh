#!/bin/bash
# Check the installed workspace without changing model weights or starting a run.
set -eo pipefail
cd "$(dirname "$0")/.."
for file in ../env.sh ../active-adaptation/scripts/train_ppo.py \
    ../weave24/newrl/data/weave/smalltable_rollout.npz \
    genrl/src/genrl/contact/geometry.py data/meta.yaml data/objects/smalltable/smalltable.obj \
    outputs/rollout4/inputs/{bank,reference_pairs}.npz \
    outputs/{generated_motion_novel_reconstruct,reference_pairs,guides,hand_style}.npz \
    outputs/history/bank/{extend_bc_wrist,fidelity/Surface15}/final.pt; do
    [[ -s "$file" ]] || { echo "Missing $file" >&2;exit 1; }
done
test -d src/assets/unitree_g1
test -d genrl/assets/unitree_g1/meshes
source scripts/env.sh
python scripts/artifact_paths.py outputs/pilot_v2/identity outputs/history/bank/extend_bc_wrist/final.pt
printf 'Workspace and 3BC controller verified in %s\n' "$PWD"
