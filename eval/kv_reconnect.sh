#!/usr/bin/env bash
# Run only after the local collector has archived the final post-reconnect drain.
set -euo pipefail
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
queue=runs/K1-triton-queue-01
attempt=${1:-01}
case "$attempt" in
    01) suffix="" ;;
    02) suffix="-02" ;;
    *) exit 2 ;;
esac
tag=K1-triton-fp8-reconnect-$attempt-kv-long32
run=runs/$tag
main=runs/A3-ep6-graph-01
aux=runs/K1-pp2-ta-fp8-clean-01
gateway=runs/G15-static-K1-triton/routes.jsonl
plan=runs/client-input-v1/dev-kv-aux-32x4096.jsonl
base=runs/K1-triton-bf16-raw-01-kv-long32/engine
out=runs/wire-K1-triton-fp8-vs-K1-triton-bf16/long32-reconnect$suffix
test -s "$queue/fp8-long32-recheck$suffix.drained"
test -s "$run/reconnect.json"
test -s "$run/wsl-tunnel-journal.txt"
"$py" eval/recover_sweep.py "$tag" --glob "$tag" --gateway-log "$gateway" \
    --tokens "$main"/tokens-*.jsonl "$aux"/tokens-*.jsonl --steps "$main"/steps-*.jsonl "$aux"/steps-*.jsonl >/dev/null
test -s "$run/engine/score.json"
"$py" eval/transport_audit.py "$run" "$run/engine" > "$run/engine/transport-audit.json"
"$py" eval/kv_pressure.py "$plan" "$run/engine" "$aux" > "$run/engine/full-kv-pressure.json"
mkdir -p "$out"
if ! "$py" eval/route_match.py "$plan" "$base/routes.jsonl" "$run/engine/routes.jsonl" > "$out/routing.json"; then
    "$py" -c 'import json,sys; assert not json.load(open(sys.argv[1]))["changed"]' "$out/routing.json"
fi
"$py" analysis/matched_layout.py "$base" "$run/engine" "$out/whole"
date -Iseconds > "$queue/fp8-long32-recheck$suffix.scored"
