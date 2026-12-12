#!/bin/bash
set -euo pipefail
exec 8>runs/.network-io.lock
flock -x 8
base=/workspace/moe/high-concurrency-20261211
remote() { bash launch/ssh-vast.sh "$@"; }
dest=runs/A1-convert-02
remote "tar -C $base/qwen-experts-w4 -czf - conversion.json model.safetensors.index.json config.json" | tar -C "$dest" -xzf -
remote "cd $base/qwen-experts-w4 && sha256sum config.json conversion.json model.safetensors.index.json" > "$dest/checkpoint-files.sha256"
