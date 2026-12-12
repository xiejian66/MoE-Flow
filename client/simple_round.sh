#!/usr/bin/env bash
# Collect matched development and independent validation evidence while a simple layout is resident.
set -euo pipefail
layout=${1:?A3, A4 or B4}
case $layout in A3|A4|B4) ;; *) exit 2 ;; esac
tag=$layout-simple
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
dev() {
    local prefix=$1 suite=$2 result=$3
    if [[ ! -s runs/$prefix-$suite/$result ]]; then
        flock -x runs/.network-io.lock bash client/dev_round.sh "$prefix" "$suite"
    fi
}
steady() {
    local k=$1 run=runs/$tag-raw-$1-pressure-01
    if [[ ! -s $run/replay/score.json ]]; then
        "$py" client/window_round.py "runs/dev-pressure-v1/$k" "$run" --workload development
    fi
}
# A3 and A4 already have development mixed24 and 2.5 RPS measurements.
if [[ $layout == B4 ]]; then dev "$tag-raw-01" mixed score.json; steady k64; fi
dev "$tag-raw-01" burst score.json
bash client/rate_probe.sh "$tag-raw-01" 0.5 1 2 2.5
dev "$tag-validation-01" validation-mixed score.json
dev "$tag-validation-01" validation-quality quality.json
if [[ $layout == A4 ]]; then steady k128; fi
if [[ $layout == B4 ]]; then "$py" client/reconnect_diagnostic.py "$tag" --primary-tag "$tag-raw-01"; fi
"$py" client/reconnect_diagnostic.py "$tag" --primary-tag "$tag-validation-01" --suite validation-mixed
final=runs/$tag-validation-01-validation-quality/final-state.jsonl
if [[ ! -s $final ]]; then "$py" client/drain.py "$final"; fi
