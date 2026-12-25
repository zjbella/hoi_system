cd "$(dirname "${BASH_SOURCE[0]}")/.."
source ../env.sh
export PROJECT=$PWD PYTHONPATH="$PWD/src:$PWD/../genrl/src:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
export GPU_IDS=${CARD:-6}
