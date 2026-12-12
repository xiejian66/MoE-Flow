#!/usr/bin/env bash
# Run the registered EP6 + PP2 25/23 composition with backlog routing.
set -euo pipefail
tag=B-backlog-cut25
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
dev() {
    local prefix=$1 suite=$2 result=$3
    if [[ ! -s runs/$prefix-$suite/$result ]]; then
        flock -x runs/.network-io.lock bash client/dev_round.sh "$prefix" "$suite"
    fi
}
dev "$tag-raw-01" mixed score.json
dev "$tag-raw-01" burst score.json
pressure=runs/$tag-raw-k64-pressure-01
if [[ ! -s $pressure/replay/score.json ]]; then
    "$py" client/window_round.py runs/dev-pressure-v1/k64 "$pressure" --workload development
fi
dev "$tag-validation-01" validation-mixed score.json
dev "$tag-validation-01" validation-quality quality.json
"$py" client/reconnect_diagnostic.py "$tag" --primary-tag "$tag-raw-01"
"$py" client/reconnect_diagnostic.py "$tag" --primary-tag "$tag-validation-01" --suite validation-mixed
final=runs/$tag-validation-01-validation-quality/final-state.jsonl
if [[ ! -s $final ]]; then "$py" client/drain.py "$final"; fi
