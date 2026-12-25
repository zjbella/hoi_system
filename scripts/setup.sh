#!/bin/bash
# Run once in a sibling directory of hoi_bank, genrl, active-adaptation and env.sh.
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs
link() {
 test -e "$1"
 if [[ ! -e $2 ]];then ln -s "$(realpath --relative-to="$(dirname "$2")" "$1")" "$2";fi
 [[ "$(realpath "$1")" == "$(realpath "$2")" ]]
}
link ../hoi_bank/data data
link ../hoi_bank/src/assets src/assets
for f in generated_motion_novel_reconstruct reference_pairs guides hand_style;do
 link "../hoi_bank/outputs/$f.npz" "outputs/$f.npz"
done
test -f ../genrl/src/genrl/contact/geometry.py
test -f ../env.sh
