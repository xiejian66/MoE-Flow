#!/usr/bin/env bash
set -euo pipefail
format=${1:?bf16 or fp8}
aux=runs/${2:?auxiliary launch directory}
case "$format" in bf16|fp8|bf16-eager|fp8-eager|triton-bf16|triton-fp8) ;; *) exit 2 ;; esac
tag=K1-$format-raw-01
main=runs/A3-ep6-graph-01
gate=runs/${3:-G11-static-K1}/routes.jsonl
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
"$py" eval/recover_sweep.py "$tag" --glob "$tag-*" --gateway-log "$gate" --tokens "$main"/tokens-*.jsonl "$aux"/tokens-*.jsonl \
    --steps "$main"/steps-*.jsonl "$aux"/steps-*.jsonl >/dev/null
steady=runs/K1-$format-raw-k64-pressure-01
if [[ ! -f "$steady/engine/score.json" ]]; then
    "$py" eval/recover_window.py "$steady" --gateway "$gate" --services "$main" "$aux" --wait-s 150 >/dev/null
fi
burst=runs/$tag-burst
"$py" eval/burst.py runs/client-input-v1/dev-burst-32.jsonl "$burst" "$burst/engine" --gateway "$gate" > "$burst/engine/burst-recovery.json"
for suite in quality-aux quality-aux-long quality-aux-single; do
    plan=runs/client-input-v1/dev-qa-aux.jsonl
    if [[ $suite == quality-aux-long ]]; then plan=runs/client-input-v1/dev-qa-aux-long-reference.jsonl; fi
    if [[ $suite == quality-aux-single ]]; then plan=runs/client-input-v1/dev-qa-aux-single.jsonl; fi
    r=runs/$tag-$suite
    [[ -s "$r/quality.json" ]] || continue
    "$py" eval/check_aux_routes.py "$plan" "$r" --gateway-log "$gate" --expected-name aux --out "$r/aux-routes.json"
done
for shape in 8 32; do
    plan=runs/K0-aux-context-pair-input-01/ctx-4096.jsonl
    if [[ $shape == 32 ]]; then plan=runs/client-input-v1/dev-kv-aux-32x4096.jsonl; fi
    e=runs/$tag-kv-long$shape/engine
    if [[ -s $e/score.json ]]; then "$py" eval/kv_pressure.py "$plan" "$e" "$aux" > "$e/full-kv-pressure.json"; fi
done
if [[ $format == *fp8* ]]; then
    parent=K1-${format/fp8/bf16}
    child=K1-$format
    "$py" eval/wire_pair.py "$parent" "$child" --primary >/dev/null
    for shape in 8 32; do
        b=runs/$parent-raw-01-kv-long$shape/engine
        c=runs/$child-raw-01-kv-long$shape/engine
        [[ -s $b/score.json && -s $c/score.json ]] || continue
        plan=runs/K0-aux-context-pair-input-01/ctx-4096.jsonl
        if [[ $shape == 32 ]]; then plan=runs/client-input-v1/dev-kv-aux-32x4096.jsonl; fi
        o=runs/wire-$child-vs-$parent/long$shape
        mkdir -p "$o"
        if ! "$py" eval/route_match.py "$plan" "$b/routes.jsonl" "$c/routes.jsonl" > "$o/routing.json"; then
            "$py" -c 'import json,sys; assert not json.load(open(sys.argv[1]))["changed"]' "$o/routing.json"
        fi
        "$py" analysis/matched_layout.py "$b" "$c" "$o/whole"
    done
fi
