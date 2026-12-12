#!/usr/bin/env bash
# Reuse candidate validation and auxiliary-targeted document IDs on each single-copy reference engine.
set -euo pipefail
label=${1:?A0, A1 or Q1}
case $label in A0|A1|Q1) ;; *) exit 2 ;; esac
tag=$label-reference-graph-01
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
for suite in validation-quality quality-short quality-aux quality-aux-long; do
    if [[ ! -s runs/$tag-$suite/quality.json ]]; then
        flock -x runs/.network-io.lock bash client/dev_round.sh "$tag" "$suite"
    fi
done
final=runs/$tag-quality-aux-long/final-state.jsonl
if [[ ! -s $final ]]; then "$py" client/drain.py "$final"; fi
q=runs/ep-sequence-01
if [[ $label == A1 && -s $q/A1.ready && ! -s $q/A1-relative.drained ]]; then
    # The outer reference round owns fd 9 until all A1 traffic is drained.
    service=$(<"$q/A1.ready")
    [[ $(<runs/A1-reference-client-queue-01/service.txt) == "runs/G16-solo-native/routes.jsonl runs/$service" ]]
    "$py" client/relative_rates.py A1-reference G16-solo-native "$service" --inherit-lock 9
    test -s runs/A1-reference-relative-01/drained.json
    printf '%s\n' "$service" > "$q/A1-relative.drained.tmp"
    mv -T "$q/A1-relative.drained.tmp" "$q/A1-relative.drained"
fi
