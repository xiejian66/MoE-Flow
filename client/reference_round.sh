#!/usr/bin/env bash
# Start by hand only after the coordinator has handed over a fresh single-replica service.
set -euo pipefail
layout=${1:?A0, A1, A2 or Q1}
gateway=runs/${2:?gateway run ID}/routes.jsonl
service=runs/${3:?deployment run ID}
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
case $layout in A0|A1|A2|Q1) ;; *) exit 2 ;; esac
exec 9>runs/.client-queue.lock
flock -n -x 9
curl -fsS --max-time 8 http://127.0.0.1:18000/state |
    "$py" -c 'import json,sys; s=json.load(sys.stdin); assert [r["name"] for r in s["replicas"]]==["main"]'
tag=$layout-reference
q=runs/$tag-client-queue-01
mkdir -p "$q"
if [[ -f $q/drained.json ]]; then exit 0; fi
if [[ -e $q/service.txt ]]; then
    [[ $(<"$q/service.txt") == "$gateway $service" ]]
else
    printf '%s %s\n' "$gateway" "$service" > "$q/service.txt"
fi
if [[ $layout == A1 ]]; then
    # Include the 0.1 RPS deployment control even if the short A1 screens all failed.
    "$py" client/capacity_round.py "$tag" 0.1 --gateway "$gateway" --services "$service"
fi
if [[ $layout == A1 || $layout == A2 ]]; then
    "$py" client/capacity_bracket.py "$tag" "$layout-graph-raw-01" --min-rate 0.05 \
        --gateway "$gateway" --services "$service"
fi
bash client/baseline_load.sh "$layout"
if [[ $layout != A2 ]]; then
    bash client/baseline_quality.sh "$layout"
fi
log=$(mktemp -d "$q/drain.XXXXXXXX")/observations.jsonl
"$py" client/drain.py "$log"
tail -n 1 "$log" > "$q/drained.json.tmp"
mv "$q/drained.json.tmp" "$q/drained.json"
