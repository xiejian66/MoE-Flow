#!/usr/bin/env bash
# Run on the server. Switch only after the previous recorded job has drained.
set -euo pipefail
base=/workspace/moe/high-concurrency-20261211
cd "$base"
old=${1:?previous run id, or none}
next=${2:?new run id}
layout=${3:?ep8/ep7/ep6/ep2/pp2}
model=${4:-$base/qwen-experts-w4}
[[ "$next" =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]]
[[ ! -e "$base/runs/$next" ]]
[[ -f "$model/config.json" && -f "$model/model.safetensors.index.json" ]]
case "$layout" in
    ep8) indices=0,1,2,3,4,5,6,7;;
    ep7) indices=0,1,3,4,5,6,7;;
    ep6) indices=0,3,4,5,6,7;;
    ep2) indices=2,1;;
    pp2)
        indices=${MOE_PP_CARDS:-2,1}
        [[ "$indices" =~ ^([0-7]),([0-7])$ && "${BASH_REMATCH[1]}" != "${BASH_REMATCH[2]}" ]] || exit 2
        ;;
    *) exit 2;;
esac
if [[ "$old" != none ]]; then
    bash launch/stop.sh "$old"
    for ((i=0;i<60;i++)); do
        [[ -e "/proc/$(cat runs/"$old"/serve.pid)/fd/1" ]] || break
        sleep 1
    done
fi
for ((i=0;i<=60;i++)); do
    memory=$(nvidia-smi -i "$indices" --query-gpu=memory.used --format=csv,noheader,nounits)
    if awk '$1>30{busy=1} END{exit busy}' <<<"$memory"; then
        nohup bash launch/serve.sh "$next" "$layout" "$model" </dev/null >"$base/runs/$next.launch.log" 2>&1 &
        exit 0
    fi
    sleep 1
done
echo "Target GPUs still occupied: $memory" >&2
exit 1
