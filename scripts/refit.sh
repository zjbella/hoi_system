#!/bin/bash
# R2 uses all train requests, including a new batch of physics-labeled samples
# proposed by R1. The evaluation families were never eligible for either fit.
set -eo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
actor=${1:?actor}
d=$(realpath -e "${2:?calibration run}")
if [[ ! -s $d/refreshed/scores.json ]];then
  python scripts/outcomes.py "$d/refreshed" "$d/factor" "$d/support" "$d/fresh" --actor "$actor" >"$d/refreshed.log"
fi
if [[ ! -s $d/refreshed/response_flow.pt ]];then
  python scripts/effect_flow.py "$d/refreshed" "$d/factor" "$d/support" "$d/fresh" --actor "$actor" --target request
fi
if [[ ! -s $d/refreshed/support_estimate.pt ]];then
  python scripts/support_estimate.py "$d" --actor "$actor"
fi
