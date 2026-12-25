#!/bin/bash
set -eo pipefail
source "$(dirname "$0")/env.sh"
d="outputs/eval/${1:?eval tag}"
export MUJOCO_EGL_DEVICE_ID=${2:-0} OMP_NUM_THREADS=2
python scripts/phase_audit.py "$d"
python scripts/native_tasks.py "$d"
python scripts/grasp_audit.py "$d"
python scripts/surface_audit.py "$d"
python scripts/experiment_film.py native "$1" "$d/native.trace.npz" --scope v00 --step 5
