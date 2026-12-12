#!/usr/bin/env bash
# Join a simple layout's new validation, burst and rate screens with its actual service processes.
set -euo pipefail
layout=${1:?A3, A4 or B4}
gateway=runs/${2:?gateway run directory}/routes.jsonl
shift 2
(( $# )) || exit 2
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
tag=$layout-simple
services=()
tokens=()
steps=()
for service in "$@"; do
    services+=("runs/$service")
    tokens+=("runs/$service"/tokens-*.jsonl)
    steps+=("runs/$service"/steps-*.jsonl)
done
"$py" eval/recover_sweep.py "$tag" --glob "$tag-*" --gateway-log "$gateway" --tokens "${tokens[@]}" --steps "${steps[@]}"
for steady in runs/$tag-raw-k*-pressure-01; do
    if [[ -s $steady/replay/score.json && ! -s $steady/engine/score.json ]]; then
        "$py" eval/recover_window.py "$steady" --gateway "$gateway" --services "${services[@]}" --wait-s 150
    fi
done
burst=runs/$tag-raw-01-burst
"$py" eval/burst.py runs/client-input-v1/dev-burst-32.jsonl "$burst" "$burst/engine" --gateway "$gateway" > "$burst/engine/burst-recovery.json"
for r in runs/$tag-*-mixed "$burst"; do
    "$py" eval/transport_audit.py "$r" "$r/engine" > "$r/engine/transport-audit.json"
done
r=runs/$tag-validation-01-validation-quality
plan=runs/validation-input-v1/qa-all.jsonl
"$py" eval/quality_routes.py "$plan" "$r" "$gateway" "$r/quality-routes.json"
"$py" eval/quality.py "$plan" "$r/client.jsonl" --nll "$r/nll.jsonl" \
    --base runs/A2-graph-raw-01-validation-quality/quality-rows.jsonl \
    --rows "$r/quality-vs-ep7-rows.jsonl" > "$r/quality-vs-ep7.json"
