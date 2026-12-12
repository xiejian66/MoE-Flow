#!/usr/bin/env bash
# Local scoring follows the existing WSL archive collector without taking the traffic lock.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
exec 8>runs/.client-evidence.lock
flock -n 8
wait_archive() {
    local marker=$1 gate=runs/$2/routes.jsonl
    until [[ -s $marker ]]; do sleep 10; done
    # The collector can finish a transfer begun before the last QA request.
    # Wait for a gateway sample at least as recent as the final drain observation.
    for attempt in {1..75}; do
        if [[ -s "$gate" && runs/.last-collection -nt "$marker" ]] &&
           tail -n 1 "$gate" | "$py" -c 'import json,sys
last=json.load(sys.stdin)["server_us"]
drain=json.load(open(sys.argv[1]))
sys.exit(not (drain["drained"] and last>=drain["state"]["server_us"]))' "$marker"; then
            return
        fi
        sleep 10
    done
    echo "Archive has not reached the last drain for $marker" >&2
    return 1
}
q=runs/K1-triton-queue-01
for mode in bf16 fp8; do
    [[ ! -s "$q/$mode.scored" ]] || continue
    wait_archive "$q/$mode.drained" G15-static-K1-triton
    service=K1-pp2-ta-$mode-clean-01
    [[ $(<"$q/$mode.ready") == "$service" ]]
    bash eval/kv_evidence.sh "triton-$mode" "$service" G15-static-K1-triton
    for suite in kv-long8 kv-long32 mixed burst; do
        r=runs/K1-triton-$mode-raw-01-$suite
        test -s "$r/engine/score.json"
        "$py" eval/transport_audit.py "$r" "$r/engine" >"$r/engine/transport-audit.json"
    done
    date -Iseconds >"$q/$mode.scored"
done
q=runs/ep-sequence-01
for label in A2 A1 A0; do
    [[ ! -s "$q/$label.scored" ]] || continue
    wait_archive "runs/$label-reference-client-queue-01/drained.json" G16-solo-native
    bash eval/reference_evidence.sh "$label"
    date -Iseconds >"$q/$label.scored"
done
"$py" eval/bf16_reference.py runs/A0-reference-pairs-01 \
    runs/A0-reference-graph-01-{validation-quality,quality-short,quality-aux,quality-aux-long}
