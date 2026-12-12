#!/usr/bin/env bash
# WSL queue. Only the handoff/complete receipt releases the next GPU owner.
set -euo pipefail
cd "$(dirname "$0")/.."
id=HW0-refresh-01
handoff=runs/$id-handoff
mkdir -p "$handoff"
exec 7>"$handoff/queue.lock"
flock -xn 7
[[ ! -s "$handoff/complete" ]]
while [[ ! -s runs/ep-sequence-01/A0.drained ]]; do sleep 5; done
[[ $(<runs/ep-sequence-01/A0.drained) == A0-ep8-graph-01 ]]
[[ -s runs/A0-ep8-routes-01-request/hist.json ]]
for suite in validation-quality quality-short quality-aux quality-aux-long; do
    [[ -s "runs/A0-reference-graph-01-$suite/quality.json" ]]
done
[[ -s runs/A0-reference-graph-01-mixed/score.json ]]
[[ -s runs/A0-reference-raw-k64-pressure-01/replay/score.json ]]
while systemctl --user is-active --quiet moe-ep-runtime-1212; do sleep 3; done
date -Is > "$handoff/ep-finished"
exec /bin/bash launch/hw0-slot.sh "$id"
