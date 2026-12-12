#!/usr/bin/env bash
# Collect the remaining complementary development workloads on the two original EP reference layouts.
set -euo pipefail
layout=${1:?A0, A1, A2 or Q1}
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
tag=$layout-reference-graph-01
case $layout in
    A0|Q1)
        if [[ ! -s runs/$tag-mixed/score.json ]]; then
            flock -x runs/.network-io.lock bash client/dev_round.sh "$tag" mixed
        fi
        profiles=(k64)
        ;;
    A1)
        for suite in mixed burst validation-mixed; do
            if [[ ! -s runs/$tag-$suite/score.json ]]; then
                flock -x runs/.network-io.lock bash client/dev_round.sh "$tag" "$suite"
            fi
        done
        profiles=(k64 k128 k256)
        ;;
    A2) profiles=(r16) ;;
    *) exit 2 ;;
esac
for profile in "${profiles[@]}"; do
    r=runs/$layout-reference-raw-$profile-pressure-01
    if [[ ! -s $r/replay/score.json ]]; then
        "$py" client/window_round.py runs/dev-pressure-v1/$profile "$r" --workload development --timeout 120
    fi
done
