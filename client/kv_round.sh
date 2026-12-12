#!/usr/bin/env bash
# Compare clean configurations using a matched attention backend and different KV cache dtypes.
set -euo pipefail
format=${1:?bf16 or fp8}
case "$format" in bf16|fp8|bf16-eager|fp8-eager|triton-bf16|triton-fp8) ;; *) exit 2 ;; esac
tag=K1-$format-raw-01
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
dev_suite() {
    local suite=$1 result=$2
    if [[ -s "runs/$tag-$suite/$result" ]]; then return; fi
    flock -x runs/.network-io.lock bash client/dev_round.sh "$tag" "$suite"
}
if [[ $format == triton-* ]]; then
    dev_suite codec-preflight score.json
    dev_suite quality-aux-single quality.json
    workloads=(kv-long8 kv-long32 mixed burst)
elif [[ $format == *-eager ]]; then
    for suite in quality-aux-single quality-aux quality-aux-long; do dev_suite "$suite" quality.json; done
    workloads=(kv-long8 mixed burst)
else
    workloads=(codec-preflight mixed burst kv-long8)
fi
for suite in "${workloads[@]}"; do
    dev_suite "$suite" score.json
done
pressure=runs/K1-$format-raw-k64-pressure-01
if [[ ! -s "$pressure/replay/score.json" ]]; then
    "$py" client/window_round.py runs/dev-pressure-v1/k64 "$pressure" --workload development
fi
for suite in quality-aux quality-aux-long; do
    dev_suite "$suite" quality.json
done
state=runs/$tag-quality-aux-long/final-state.jsonl
if [[ ! -s "$state" ]]; then "$py" client/drain.py "$state"; fi
"$py" client/reconnect_diagnostic.py "K1-$format" --primary-tag "$tag"
