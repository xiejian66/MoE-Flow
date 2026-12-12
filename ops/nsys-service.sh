#!/usr/bin/env bash
# Start one instrumented development service. Do not collect scored runs in this process.
set -euo pipefail
cd /workspace/moe/high-concurrency-20261211
id=${1:?unique service run ID}
[[ "$id" =~ ^[A-Za-z][A-Za-z0-9_-]+$ ]]
exec nsys launch --session-new="$id" --trace=cuda,nvtx --cuda-event-trace=true \
    bash launch/serve.sh "$@"
