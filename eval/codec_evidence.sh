#!/usr/bin/env bash
# Recompute a complete fixed-router wire comparison from the recovered service files.
set -euo pipefail
mode=${1:?C0, C1, C2 or C3}
case "$mode" in
    C0) primary=S1-static ;;
    C1|C2) primary=C0-fixed ;;
    C3) primary=C2-fixed ;;
    *) exit 2 ;;
esac
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
main=runs/A3-ep6-graph-01
aux=runs/$mode-pp2-clean-01
gateway=runs/G9-fixed-C/routes.jsonl
prefix=$mode-fixed-raw-01
for pattern in "$prefix-*" "$mode-fixed-reconnect-01-mixed"; do
    "$py" eval/recover_sweep.py "$mode" --glob "$pattern" --tokens "$main"/tokens-*.jsonl "$aux"/tokens-*.jsonl \
        --steps "$main"/steps-*.jsonl "$aux"/steps-*.jsonl --gateway-log "$gateway"
done
for run in "runs/$mode-fixed-raw-k64-pressure-01" "runs/$mode-fixed-clean-capacity-r2p5-01"; do
    if [[ -e "$run/schedule.json" && ! -e "$run/engine/score.json" ]]; then
        "$py" eval/recover_window.py "$run" --gateway "$gateway" --services "$main" "$aux" --wait-s 150
    fi
done
for suite in quality-aux quality-aux-long; do
    manifest=runs/client-input-v1/dev-qa-aux.jsonl
    if [[ $suite == quality-aux-long ]]; then manifest=runs/client-input-v1/dev-qa-aux-long-reference.jsonl; fi
    run=runs/$prefix-$suite
    "$py" eval/check_aux_routes.py "$manifest" "$run" --gateway-log "$gateway" --expected-name aux --out "$run/aux-routes.json"
done
"$py" eval/wire_pair.py "$primary" "$mode-fixed" --primary
if [[ $primary != S1-static ]]; then "$py" eval/wire_pair.py S1-static "$mode-fixed"; fi
if [[ $mode == C3 ]]; then "$py" eval/wire_pair.py C1-fixed C3-fixed; fi
