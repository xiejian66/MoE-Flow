#!/usr/bin/env bash
set -euo pipefail
# Run on the reserved server, from the project root, in a granted two-GPU slot.
run=runs/${1:?unique run ID required}
shift
mkdir "$run"
exec > >(tee "$run/command.log") 2>&1
source /workspace/moe/venv/bin/activate
cards=()
for i in 2 1; do cards+=("$(nvidia-smi -i "$i" --query-gpu=uuid --format=csv,noheader)"); done
export CUDA_VISIBLE_DEVICES="${cards[0]},${cards[1]}" CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,P2P,SHM,NET NCCL_DEBUG_FILE="$PWD/$run/nccl-%h-%p.log"
printf '%q ' bash cuda/probe.sh "${run#runs/}" "$@" > "$run/command.txt"
printf '\n' >> "$run/command.txt"
echo "HARDWARE $CUDA_VISIBLE_DEVICES"
date -Iseconds
nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,driver_version,memory.used,utilization.gpu --format=csv > "$run/device.csv"
sha256sum cuda/*.py cuda/build.sh cuda/probe.sh cuda/libboundary.so moe-ep-topology-study/high-concurrency/boundary.cu > "$run/inputs.sha256"
library=cuda/libboundary.so
if [[ ${MOE_PP_BACKEND:-segments} == bitmap ]]; then
    library=cuda/libboundary_rows.so
    sha256sum cuda/row_boundary.cu "$library" >> "$run/inputs.sha256"
fi
echo "MOE_PP_BACKEND=${MOE_PP_BACKEND:-segments}"
python cuda/check_boundary.py --lib "$library" > "$run/check.jsonl"
torchrun --standalone --nproc-per-node=2 cuda/replay_link.py --out-dir "$run" "$@"
# Profiling follows timing; a separate directory prevents data mixing.
if [[ ${MOE_PP_NSYS:-0} == 1 ]]; then
    nsys profile -o "$run/kernels" --sample=none --cpuctxsw=none --trace=cuda,nvtx \
        torchrun --standalone --nproc-per-node=2 cuda/replay_link.py \
        --rounds 1 --steps 2 --out-dir "$run/profiled" "$@"
    nsys stats --report cuda_gpu_kern_sum --format csv "$run/kernels.nsys-rep" > "$run/kernel-names.csv"
fi
date -Iseconds
