#!/usr/bin/env bash
# Run on the WSL client when the matching clean PP2 codec is serving on G9.
set -euo pipefail
mode=${1:?C0, C1, C2 or C3}
case "$mode" in C0|C1|C2|C3) ;; *) exit 2 ;; esac
name=$mode-fixed-raw-01
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
curl --max-time 10 -fsS http://127.0.0.1:18000/state |
    "$py" -c 'import json,sys; s=json.load(sys.stdin); assert s["policy"]=="static" and [r["name"] for r in s["replicas"]]==["main","aux"]'
flock -x runs/.network-io.lock bash client/dev_round.sh "$name" codec-preflight
"$py" -c 'import json,sys; r=json.loads(open(sys.argv[1]).read()); assert r["status"]=="success" and r["usage"]["completion_tokens"]==16' "runs/$name-codec-preflight/client.jsonl"
flock -x runs/.network-io.lock bash client/dev_round.sh "$name" mixed
"$py" client/window_round.py runs/dev-pressure-v1/k64 "runs/$mode-fixed-raw-k64-pressure-01" --workload development
for suite in quality-aux quality-aux-long; do
    flock -x runs/.network-io.lock bash client/dev_round.sh "$name" "$suite"
done
short="runs/$mode-fixed-raw-k64-pressure-01/replay/score.json"
if "$py" -c 'import json,sys; s=json.load(open(sys.argv[1])); sys.exit(0 if s["send_valid"] and s["pass_ratio"]>=.95 else 1)' "$short"; then
    "$py" client/window_round.py runs/dev-capacity-v1/r2p5 "runs/$mode-fixed-clean-capacity-r2p5-01" --workload development
fi
"$py" client/drain.py "runs/$name-quality-aux-long/final-state.jsonl"
"$py" client/reconnect_diagnostic.py "$mode"
