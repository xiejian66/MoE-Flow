#!/usr/bin/env bash
# Run the two matched KV formats in their corresponding clean service slots.
set -euo pipefail
q=runs/K1-triton-queue-01
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
mkdir -p "$q"
for mode in bf16 fp8; do
    [[ -f "$q/$mode.drained" ]] && continue
    until [[ -f "$q/$mode.ready" ]]; do sleep 5; done
    (
        exec 9>runs/.client-queue.lock
        flock -x 9
        until curl -fsS --max-time 6 http://127.0.0.1:18000/state |
            "$py" -c 'import json,sys; s=json.load(sys.stdin); assert s["policy"]=="static" and [r["name"] for r in s["replicas"]]==["main","aux"] and all(r["active"]==r["pending_requests"]==0 and 0<=s["server_us"]-r["sample_us"]<=2_000_000 for r in s["replicas"])'
        do sleep 8; done
        bash client/kv_round.sh "triton-$mode"
        log=$(mktemp -d "$q/$mode-drain.XXXXXXXX")/drain.jsonl
        "$py" client/drain.py "$log"
        tail -n 1 "$log" > "$q/$mode.drained.tmp"
        mv "$q/$mode.drained.tmp" "$q/$mode.drained"
    )
done
