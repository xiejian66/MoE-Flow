#!/usr/bin/env bash
# Reuse each development screen across deployments; every submitted probe has its own clock and drain evidence.
set -euo pipefail
tag=${1:?deployment prefix}
shift
(( $# )) || exit 2
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
for rate in "$@"; do
    screen=runs/$tag-decode-r${rate/./p}
    if [[ ! -s $screen/score.json ]]; then
        flock -x runs/.network-io.lock "$py" client/calibrate.py "$tag" --rates "$rate"
    fi
done
