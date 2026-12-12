#!/usr/bin/env bash
# Use after the coordinator has confirmed the clean frozen candidate or its fixed parent.
set -euo pipefail
mode=${1:?C0 or C4}
case "$mode" in C0|C4) ;; *) exit 2 ;; esac
tag=$mode-fixed-validation-01
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
for suite in codec-preflight validation-mixed burst validation-quality-aux; do
    flock -x runs/.network-io.lock bash client/dev_round.sh "$tag" "$suite"
done
"$py" client/drain.py "runs/$tag-validation-quality-aux/final-state.jsonl"
