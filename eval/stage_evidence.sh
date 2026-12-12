#!/usr/bin/env bash
# Reassemble a fixed-router scheduler or PP layer-cut round from archived events.
set -euo pipefail
tag=${1:?run prefix}
aux=runs/${2:?auxiliary launch directory}
main=runs/A3-ep6-graph-01
gate=runs/G9-fixed-C/routes.jsonl
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
"$py" eval/recover_sweep.py "$tag" --glob "$tag-*" --gateway-log "$gate" --tokens "$main"/tokens-*.jsonl "$aux"/tokens-*.jsonl \
    --steps "$main"/steps-*.jsonl "$aux"/steps-*.jsonl
burst=runs/$tag-burst
"$py" eval/burst.py runs/client-input-v1/dev-burst-32.jsonl "$burst" "$burst/engine" --gateway "$gate" > "$burst/engine/burst-recovery.json"
