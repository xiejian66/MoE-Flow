#!/usr/bin/env bash
# WSL only. The runtime operator writes the service ID once the solo gateway is ready.
set -euo pipefail
cd "$(dirname "$0")/.."
q=runs/ep-sequence-01
mkdir -p "$q"
exec 8>"$q/client.lock"
flock -n 8
for slot in A2:A2-ep7-clean-02 A1:A1-ep8-clean-02 A0:A0-ep8-graph-01; do
    label=${slot%%:*}
    service=${slot#*:}
    if [[ -s $q/$label.drained ]]; then
        [[ $(<"$q/$label.drained") == "$service" ]]
        continue
    fi
    until [[ -s $q/$label.ready ]]; do sleep 5; done
    [[ $(<"$q/$label.ready") == "$service" ]]
    bash client/reference_round.sh "$label" G16-solo-native "$service"
    run=runs/$label-reference-client-queue-01
    test -s "$run/drained.json"
    [[ $(<"$run/service.txt") == "runs/G16-solo-native/routes.jsonl runs/$service" ]]
    printf '%s\n' "$service" >"$q/$label.drained.tmp"
    mv -T "$q/$label.drained.tmp" "$q/$label.drained"
done
