#!/usr/bin/env bash
# Compare backlog+25/23 with backlog+24/24 on the same plan and quality questions.
set -euo pipefail
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
gateway=runs/${1:?gateway run directory}/routes.jsonl
main=runs/A3-ep6-graph-01
aux=runs/${2:?auxiliary service directory}
tag=B-backlog-cut25
"$py" eval/recover_sweep.py "$tag" --glob "$tag-*" --gateway-log "$gateway" \
    --tokens "$main"/tokens-*.jsonl "$aux"/tokens-*.jsonl --steps "$main"/steps-*.jsonl "$aux"/steps-*.jsonl
steady=runs/$tag-raw-k64-pressure-01
if [[ ! -s $steady/engine/score.json ]]; then
    "$py" eval/recover_window.py "$steady" --gateway "$gateway" --services "$main" "$aux" --wait-s 150
fi
"$py" eval/ttft_parts.py "$steady/replay" "$steady/engine" --gateway "$gateway" > "$steady/engine/causal-ttft.jsonl"
comparison=runs/$tag-vs-native-backlog
"$py" eval/window_pair.py runs/dev-pressure-v1/k64/manifest.jsonl runs/S1-backlog-raw-k64-pressure-01/engine \
    "$steady/engine" "$comparison/steady"
for suite in mixed burst validation-mixed; do
    c=runs/$tag-raw-01-$suite
    b=runs/S1-backlog-raw-01-$suite
    case $suite in
        mixed) plan=runs/client-input-v1/dev-mixed-r2.jsonl ;;
        burst) plan=runs/client-input-v1/dev-burst-32.jsonl
            "$py" eval/burst.py "$plan" "$c" "$c/engine" --gateway "$gateway" > "$c/engine/burst-recovery.json" ;;
        validation-mixed) plan=runs/validation-input-v1/mixed-96.jsonl
            c=runs/$tag-validation-01-$suite
            b=runs/S1-backlog-validation-02-$suite ;;
    esac
    mkdir -p "$comparison/$suite"
    "$py" eval/transport_audit.py "$c" "$c/engine" > "$c/engine/transport-audit.json"
    "$py" eval/route_match.py "$plan" "$b/engine/routes.jsonl" "$c/engine/routes.jsonl" > "$comparison/$suite/routing.json" || true
    "$py" analysis/matched_layout.py "$b/engine" "$c/engine" "$comparison/$suite/whole"
done
r=runs/$tag-validation-01-validation-quality
plan=runs/validation-input-v1/qa-all.jsonl
"$py" eval/quality_routes.py "$plan" "$r" "$gateway" "$r/quality-routes.json"
"$py" eval/quality.py "$plan" "$r/client.jsonl" --nll "$r/nll.jsonl" \
    --base runs/S1-backlog-validation-02-validation-quality/quality-rows.jsonl \
    --rows "$r/quality-paired-rows.jsonl" > "$r/quality-paired.json"
