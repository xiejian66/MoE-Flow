#!/bin/bash
set -euo pipefail
exec 8>runs/.network-io.lock
flock -x 8
base=/workspace/moe/high-concurrency-20261211
remote() { bash launch/ssh-vast.sh "$@"; }
remote "mkdir -p $base/runs"
tar -czf - "$@" | remote "tar -xzf - -C $base"
