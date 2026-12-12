#!/bin/bash
# Open a four-iteration Torch profiler window on one or more running backends.
set -euo pipefail
action=${1:?start or stop}
label=${2:?diagnostic run id}
shift 2
[[ "$label" =~ ^[A-Za-z0-9_-]+$ ]]
base=/workspace/moe/high-concurrency-20261211
for id in "$@"; do
    [[ "$id" =~ ^[A-Za-z0-9_-]+$ ]]
    dir=$base/runs/$id
    grep -F -- '--profiler-config' "$dir/command.txt" >/dev/null
    layout=$(sed -n 's/^layout=//p' "$dir/launch.env")
    port=18101
    if [[ "$layout" == pp2 || "$layout" == ep2 ]]; then port=18102; fi
    recorded_port=$(sed -n 's/^port=//p' "$dir/launch.env")
    if [[ -n "$recorded_port" ]]; then port=$recorded_port; fi
    case "$action" in
    start)
        payload=$(printf '{"max_iterations":4,"profile_prefix":"%s"}' "$label")
        curl -sS --fail-with-body --max-time 120 -X POST "http://127.0.0.1:$port/start_profile" -H 'Content-Type: application/json' --data "$payload"
        ;;
    stop)
        curl -sS --fail-with-body --max-time 240 -X POST "http://127.0.0.1:$port/stop_profile"
        ;;
    *) exit 2;;
    esac
    date --iso-8601=ns >> "$dir/profile-$label-$action.log"
done
