#!/usr/bin/env bash
# Run inside the reserved GPU host with the entire project service group drained and stopped.
set -euo pipefail
cd /workspace/moe/high-concurrency-20261211
id=${1:?unique HW0 run id}
[[ "$id" =~ ^HW0-refresh-[0-9]+$ ]]
run="$PWD/runs/$id"
mkdir "$run"
exec >"$run/refresh.log" 2>&1
trap 'echo $? > "$run/exit"' EXIT
source /workspace/moe/venv/bin/activate
date -Is
echo "$$" > "$run/refresh.pid"
printf 'bash launch/hw0-refresh.sh %s\n' "$id" > "$run/command.txt"
cp launch/hw0-refresh.sh engine/pcie_probe.py moe-ep-topology-study/straggler/isolation_probe.py "$run/"
sha256sum launch/hw0-refresh.sh engine/pcie_probe.py moe-ep-topology-study/straggler/isolation_probe.py > "$run/manifest.sha256"
nvidia-smi --query-gpu=index,uuid,pci.bus_id,memory.used --format=csv > "$run/physical.csv"
nvidia-smi topo -m > "$run/topology.txt"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | paste -sd, -)
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
python engine/pcie_probe.py > "$run/pinned-and-p2p.jsonl"
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,P2P,SHM,NET
export NCCL_DEBUG_FILE="$run/nccl-%p.log"
torchrun --standalone --nproc-per-node=8 moe-ep-topology-study/straggler/isolation_probe.py > "$run/isolation.log" 2>&1
unset NCCL_DEBUG NCCL_DEBUG_SUBSYS NCCL_DEBUG_FILE
date -Is
sha256sum cuda/{libboundary.so,libboundary_rows.so,pp_codec.py,check_boundary.py,check_bitmap.py} >> "$run/manifest.sha256"
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)
echo "bitmap CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
MOE_PP_BACKEND=bitmap python -B cuda/check_boundary.py --lib cuda/libboundary_rows.so > "$run/check.jsonl"
python -B cuda/check_bitmap.py --legacy-lib cuda/libboundary.so --bitmap-lib cuda/libboundary_rows.so > "$run/cross.jsonl"
nvidia-smi --query-gpu=index,uuid,memory.used --format=csv > "$run/after.csv"
date -Is
