#!/usr/bin/env bash
set -euo pipefail
mode=${1:?C0 or C4}
service=${2:?archived name of the auxiliary clean service}
case "$mode" in C0|C4) ;; *) exit 2 ;; esac
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
gateway=runs/G9-fixed-C/routes.jsonl
tag=$mode-fixed-validation-01
main=runs/A3-ep6-graph-01
aux=runs/$service
"$py" eval/recover_sweep.py "$tag" --glob "$tag-*" --tokens "$main"/tokens-*.jsonl "$aux"/tokens-*.jsonl \
    --steps "$main"/steps-*.jsonl "$aux"/steps-*.jsonl --gateway-log "$gateway"
burst=runs/$tag-burst
"$py" eval/burst.py runs/client-input-v1/dev-burst-32.jsonl "$burst" "$burst/engine" --gateway "$gateway" > "$burst/engine/burst-recovery.json"
plan=runs/validation-input-v1/qa-aux.jsonl
run=runs/$tag-validation-quality-aux
"$py" eval/check_aux_routes.py "$plan" "$run" --gateway-log "$gateway" --expected-name aux --out "$run/aux-routes.json"
native=runs/S1-static-raw-01-validation-quality-aux/quality-rows.jsonl
parent=$native
if [[ $mode == C4 ]]; then parent=runs/C0-fixed-validation-01-validation-quality-aux/quality-rows.jsonl; fi
"$py" eval/quality.py "$plan" "$run/client.jsonl" --nll "$run/nll.jsonl" --base "$parent" --rows "$run/quality-paired-rows.jsonl" > "$run/quality-paired.json"
if [[ $mode == C4 ]]; then
    "$py" eval/quality.py "$plan" "$run/client.jsonl" --nll "$run/nll.jsonl" --base "$native" --rows "$run/quality-vs-native-rows.jsonl" > "$run/quality-vs-native.json"
    for suite in validation-mixed burst; do
        dest=runs/C4-fixed-validation-01-$suite/comparison
        b=runs/C0-fixed-validation-01-$suite/engine
        c=runs/C4-fixed-validation-01-$suite/engine
        plan=runs/validation-input-v1/mixed-96.jsonl
        if [[ $suite == burst ]]; then plan=runs/client-input-v1/dev-burst-32.jsonl; fi
        mkdir -p "$dest"
        "$py" eval/route_match.py "$plan" "$b/routes.jsonl" "$c/routes.jsonl" > "$dest/routing.json" || true
        "$py" analysis/matched_layout.py "$b" "$c" "$dest/whole"
        if "$py" -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1]))["identical"])' "$dest/routing.json"; then
            for replica in main aux; do "$py" analysis/matched_layout.py "$b" "$c" "$dest/$replica" --replica "$replica"; done
        fi
    done
fi
