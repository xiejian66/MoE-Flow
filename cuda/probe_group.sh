#!/usr/bin/env bash
set -euo pipefail
id=${1:?unique run ID required}
shift
run=runs/$id
mkdir "$run"
exec > >(tee "$run/command.log") 2>&1
source /workspace/moe/venv/bin/activate
cards=()
for i in 2 1; do cards+=("$(nvidia-smi -i "$i" --query-gpu=uuid --format=csv,noheader)"); done
export CUDA_VISIBLE_DEVICES="${cards[0]},${cards[1]}" CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
printf '%q ' env "MOE_PP_BACKEND=${MOE_PP_BACKEND:-segments}" "MOE_GROUP_PROFILE=${MOE_GROUP_PROFILE:-1}" bash cuda/probe_group.sh "$id" "$@" > "$run/command.txt"
printf '\n' >> "$run/command.txt"
date -Iseconds
nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,memory.used --format=csv > "$run/device.csv"
sha256sum cuda/{probe_group.sh,group_replay.py,sequence_replay.py,moe_pp_worker.py,pp_codec.py,check_boundary.py,select_wire.py,trace_pp.py,libboundary.so} > "$run/inputs.sha256"
echo "MOE_PP_BACKEND=${MOE_PP_BACKEND:-segments}"
if [[ ${MOE_PP_BACKEND:-segments} == bitmap ]]; then
    sha256sum cuda/{row_boundary.cu,libboundary_rows.so} >> "$run/inputs.sha256"
fi
awk '{print $2}' "$run/inputs.sha256" | tar -czf "$run/sources-and-library.tar.gz" -T -
profile=()
if [[ ${MOE_GROUP_PROFILE:-1} == 1 ]]; then profile=(--profile); fi
torchrun --standalone --nproc-per-node=2 cuda/group_replay.py --out-dir "$run" "${profile[@]}" "$@"
date -Iseconds
if (( ${#profile[@]} )); then
    python cuda/trace_pp.py "$run/"/rank*.pt.trace.json > "$run/activity.json"
fi
