#!/usr/bin/env bash
# From the package root in WSL. Copy closed or still-growing logs without deleting local data.
set -euo pipefail
remote=/workspace/moe/h24-20261211
mkdir -p runs
exec 8>runs/.network-io.lock
flock -x 8
scope=()
if (( $# )); then
    [[ $# == 1 && $1 =~ ^(formal|challenge|heldout|B4-recheck)-[a-zA-Z0-9_-]+$ ]] || exit 2
    # Only the finished service's records on each tree. The final pull has no filter.
    scope=(--include="/$1-*/***" --exclude='/*')
fi
rsync -rltz --compress-level=3 --timeout=45 --partial-dir=.rsync-partial --exclude='*.pid' -e 'bash ops/rsync-ssh.sh' \
    "${scope[@]}" "moe:$remote/runs/" runs/
rsync -rltz --compress-level=3 --timeout=45 --partial-dir=.rsync-partial --exclude='*.pid' --exclude='*.safetensors' --exclude='*.so' \
    -e 'bash ops/rsync-ssh.sh' "${scope[@]}" 'moe:/workspace/moe/high-concurrency-20261211/runs/' runs/
