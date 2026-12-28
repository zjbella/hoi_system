#!/bin/bash
# Recover evaluation after early termination. Keep failed logs and identical task rows.
set -eo pipefail
source "$(dirname "$0")/env.sh"
export HOI_ARCHIVE=$(realpath -e ../weave24/newrl/data/weave/smalltable_rollout.npz)
export HOI_ROLLOUT_DIR="$PWD/outputs/rollout4/inputs"
export PROGRAM_DIM=33 HOI_PHYSICS=weave TRAIN_REPLAY=off FRESH_FEEDBACK=0 ALIGNED_NATIVE=1 RECORD=all
export CARD=${CARD:?} GPU_IDS=$CARD
unset TEACHER_SAMPLER HOI_CONFIG_ONLY
base=outputs/eval/rollout4_distill
prev=outputs/rollout4/chain/student3
for ck in "${@}"; do
  if [[ "$ck" == final ]];then
    tag=rollout4_distill
    weight="$prev/final.pt"
  else
    tag=rollout4_s3_$ck
    weight="$prev/wandb/latest-run/files/checkpoint_$ck.pt"
  fi
  dir=outputs/eval/$tag
  t=$dir/triples
  mkdir -p "$t"
  if [[ "$dir" != "$base" ]];then
    for f in native.trace.npz alignment_runtime.npz triples/pool.npz;do
      ln -sfn "$(realpath -e "$base/$f")" "$dir/$f"
    done
  fi
  cmp "$t/pool.npz" "$HOI_ROLLOUT_DIR/triples.npz"
  test -s "$weight"
  if [[ ! -s "$t/program.npz" ]]; then
     POLICY="$weight" bash scripts/evaluate.sh "$t" program >"$t/program_replay.log" 2>&1
  fi
  python scripts/triples.py "$tag" program
done
