#!/usr/bin/env bash
# Run on WSL against the exact conversion environment during a network-idle slot.
set -euo pipefail
id=${1:?new run id}
[[ "$id" =~ ^[[:alnum:]][[:alnum:]_-]*$ ]]
dir="runs/$id"
mkdir "$dir"
exec 8>runs/.network-io.lock
flock -x 8
bash launch/ssh-vast.sh 'cd /workspace/moe/high-concurrency-20261211/quant && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 nice -n 15 /workspace/moe/venv/bin/python -' <quant/edge_cases.py >"$dir/cases.json" 2>"$dir/process.log"
python3 -m json.tool "$dir/cases.json" >/dev/null
bash launch/ssh-vast.sh 'cd /workspace/moe/high-concurrency-20261211 && sha256sum quant/convert.py' >"$dir/remote-converter.sha256"
sha256sum -c "$dir/remote-converter.sha256"
sha256sum quant/edge_cases.py quant/convert.py "$dir/cases.json" > "$dir/manifest.sha256"
