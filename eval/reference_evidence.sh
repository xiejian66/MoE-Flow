#!/usr/bin/env bash
# Complete the one-replica reference results using the service IDs recorded before replay.
set -euo pipefail
layout=${1:?A0, A1, A2 or Q1}
case $layout in A0|A1|A2|Q1) ;; *) exit 2 ;; esac
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
tag=$layout-reference
q=runs/$tag-client-queue-01
read -r gate service < "$q/service.txt"
test -s "$q/drained.json"
"$py" eval/recover_sweep.py "$tag" --glob "$tag-graph-01-*" --gateway-log "$gate" \
    --tokens "$service"/tokens-*.jsonl --steps "$service"/steps-*.jsonl > /dev/null
for r in runs/"$tag"-graph-01-*; do
    if [[ -s "$r/quality.json" ]]; then
        plan=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["command"][1])' "$r/client-meta.json")
        "$py" eval/quality_routes.py "$plan" "$r" "$gate" "$r/quality-routes.json"
    elif [[ -s "$r/score.json" ]]; then
        test -s "$r/engine/score.json" || { echo "waiting for archive of $r" >&2; exit 1; }
        "$py" eval/transport_audit.py "$r" "$r/engine" > "$r/engine/transport-audit.json"
        if [[ $r == *-burst ]]; then
            "$py" eval/burst.py runs/client-input-v1/dev-burst-32.jsonl "$r" "$r/engine" \
                --gateway "$gate" > "$r/engine/burst-recovery.json"
        fi
    fi
done
for r in runs/"$tag"-raw-*-pressure-01; do
    profile=${r#runs/$tag-raw-}
    profile=${profile%-pressure-01}
    "$py" eval/resume_window.py "runs/dev-pressure-v1/$profile" "$r" "$gate" "$service"
    "$py" eval/full_progress.py "$r/engine" > "$r/engine/full-engine-progress.json"
done
