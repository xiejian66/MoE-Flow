#!/usr/bin/env bash
set -euo pipefail
id=${1:?unique run ID}
shift
(( $# > 0 ))
run=runs/$id
mkdir "$run"
source /workspace/moe/venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES
printf '%q ' bash cuda/check_real_wire.sh "$id" "$@" > "$run/command.txt"
printf '\n' >> "$run/command.txt"
sha256sum cuda/{check_real_wire.sh,check_real_wire.py,check_boundary.py,pp_codec.py,libboundary_rows.so,row_boundary.cu} "$@" > "$run/inputs.sha256"
python cuda/check_real_wire.py --lib cuda/libboundary_rows.so "$@" > "$run/check.json"
