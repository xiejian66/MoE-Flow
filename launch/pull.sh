#!/bin/bash
set -euo pipefail
exec 8>runs/.network-io.lock
flock -x 8
base=/workspace/moe/high-concurrency-20261211
for id in "$@"; do
    [[ "$id" =~ ^[A-Za-z0-9_.-]+$ && "$id" != . && "$id" != .. ]]
    mkdir -p "runs/$id"
    rsync -rlt --partial-dir=.rsync-partial --exclude='*.safetensors'         -e 'bash ops/rsync-ssh.sh' "moe:$base/runs/$id/" "runs/$id/"
done
