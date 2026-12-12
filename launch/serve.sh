#!/usr/bin/env bash
set -eu -o pipefail
run_id=${1:?run id}; layout=${2:?ep8/ep7/ep6/pp2/ep2}; model=${3:?model path}
base=/workspace/moe/high-concurrency-20261211
run="$base/runs/$run_id"
mkdir "$run"
exec >"$run/serve.log" 2>&1
source /workspace/moe/venv/bin/activate
case "$layout" in
ep8) cards=0,1,2,3,4,5,6,7; dp=8;;
ep7) cards=0,1,3,4,5,6,7; dp=7;;
ep6) cards=0,3,4,5,6,7; dp=6;;
pp2|ep2) cards=2,1; dp=2;;
*) exit 2;;
esac
port=18101
parallel=(--data-parallel-size "$dp" --enable-expert-parallel --all2all-backend allgather_reducescatter)
if [[ "$layout" == pp2 ]]; then
    parallel=(--pipeline-parallel-size 2 --distributed-executor-backend mp)
    cards=${MOE_PP_CARDS:-2,1}
    [[ "$cards" =~ ^([0-7]),([0-7])$ ]] && [[ "${BASH_REMATCH[1]}" != "${BASH_REMATCH[2]}" ]] || {
        echo "Expected two distinct physical GPU indices in [0,7]"; exit 2
    }
fi
if [[ "$layout" == pp2 || "$layout" == ep2 ]]; then port=18102; fi
if [[ -n "${MOE_PORT:-}" ]]; then
    [[ "$MOE_PORT" =~ ^1810[1-4]$ ]] || { echo "MOE_PORT must be 18101..18104"; exit 2; }
    port=$MOE_PORT
fi
parallel+=(--master-port "$((port+1000))" --data-parallel-address 127.0.0.1 --data-parallel-rpc-port "$((port+2000))")
if [[ "$layout" == pp2 && -n "${MOE_PP_LAYERS:-}" ]]; then
    if [[ ! "$MOE_PP_LAYERS" =~ ^([1-9][0-9]?),([1-9][0-9]?)$ ]]; then
        echo "Expected two positive layer counts"; exit 2
    fi
    if (( BASH_REMATCH[1] + BASH_REMATCH[2] != 48 )); then
        echo "PP2 stage lengths must sum to 48"; exit 2
    fi
    export VLLM_PP_LAYER_PARTITION="$MOE_PP_LAYERS"
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# Preserve physical nvidia-smi indices even when CUDA enumeration differs.
CUDA_VISIBLE_DEVICES=$(for i in ${cards//,/ }; do nvidia-smi -i "$i" --query-gpu=uuid --format=csv,noheader; done | paste -sd, -)
export CUDA_VISIBLE_DEVICES
export MOE_EVENT_DIR="$run" MOE_LAYOUT="$layout"
export PYTHONPATH="$base/engine:$base/cuda:$base/scheduler:${PYTHONPATH:-}"
if [[ "$layout" == pp2 && -n "${MOE_PP_MODE:-}" ]]; then
    worker=moe_pp_worker.BoundaryWorker
    if [[ -n "${MOE_PP_ROUTE_REQUEST:-}" ]]; then worker=pp_route_worker.RouteProbeWorker; fi
    parallel+=(--worker-cls "$worker")
fi
export TORCHINDUCTOR_COMPILE_THREADS=1 MAX_JOBS=2
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
if [[ "${MOE_EAGER:-1}" == 1 ]]; then parallel+=(--enforce-eager); fi
if [[ -n "${MOE_SCHEDULER_CLS:-}" ]]; then parallel+=(--scheduler-cls "$MOE_SCHEDULER_CLS"); fi
if [[ -n "${MOE_K1_KV_DTYPE:-}" ]]; then
    [[ "$layout" == pp2 && "$MOE_K1_KV_DTYPE" =~ ^(auto|fp8_e4m3)$ ]] || exit 2
    kv_backend=${MOE_K1_BACKEND:-FLASHINFER}
    [[ "$kv_backend" =~ ^(FLASHINFER|TRITON_ATTN)$ ]] || exit 2
    parallel+=(--attention-backend "$kv_backend" --kv-cache-dtype "$MOE_K1_KV_DTYPE")
    if [[ -n "${MOE_K1_KV_BYTES:-}" ]]; then
        [[ "$MOE_K1_KV_BYTES" =~ ^[1-9][0-9]*$ ]] || exit 2
        parallel+=(--kv-cache-memory-bytes "$MOE_K1_KV_BYTES" --no-enable-extensible-kv-cache)
    fi
fi
prefix_cache=--disable-prefix-caching
if [[ "${MOE_CAPTURE_ROUTES:-0}" == 1 ]]; then
    if [[ "$layout" == pp2 ]]; then
        echo "vLLM 0.34 AuxOutput Connector does not support PP>1"; exit 2
    fi
    # The installed routed-expert connector depends on native prefix-cache keys.
    # This is a fresh diagnostic service. Its replay uses a single cold request.
    prefix_cache=--enable-prefix-caching
    parallel+=(--enable-return-routed-experts)
fi
if [[ "${MOE_PROFILE:-0}" == 1 ]]; then
    parallel+=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$run/trace\",\"torch_profiler_record_shapes\":true,\"torch_profiler_with_stack\":false,\"torch_profiler_use_gzip\":true,\"ignore_frontend\":true}")
fi
date -Iseconds
echo "$$" > "$run/serve.pid"
echo "$CUDA_VISIBLE_DEVICES"
args=(vllm serve "$model" --served-model-name qwen --host 127.0.0.1 --port "$port" --api-server-count 1 --enable-request-id-headers --disable-log-requests --dtype bfloat16 --max-model-len "${MOE_MAX_LEN:-8192}" --max-num-batched-tokens "${MOE_BATCH:-1024}" --max-num-seqs "${MOE_SEQS:-64}" --gpu-memory-utilization "${MOE_GPU_MEM:-0.90}" "$prefix_cache" "${parallel[@]}")
printf 'layout=%s\nCUDA_VISIBLE_DEVICES=%s\nMOE_PP_MODE=%s\n' "$layout" "$CUDA_VISIBLE_DEVICES" "${MOE_PP_MODE:-}" > "$run/launch.env"
printf 'physical_cards=%s\nport=%s\nmaster_port=%s\ndp_rpc_port=%s\n' "$cards" "$port" "$((port+1000))" "$((port+2000))" >> "$run/launch.env"
printf 'MOE_DIAG_KV=%s\nMOE_DIAG_REPACK=%s\n' "${MOE_DIAG_KV:-0}" "${MOE_DIAG_REPACK:-0}" >> "$run/launch.env"
if [[ -n "${MOE_K1_KV_DTYPE:-}" ]]; then
    printf 'attention_backend=%s\nMOE_K1_KV_DTYPE=%s\n' "$kv_backend" "$MOE_K1_KV_DTYPE" >> "$run/launch.env"
    printf 'MOE_K1_KV_BYTES=%s\n' "${MOE_K1_KV_BYTES:-auto}" >> "$run/launch.env"
fi
sha256sum "$base/launch/serve.sh" "$base/engine/"*.py "$model/config.json" "$model/model.safetensors.index.json" >"$run/manifest.sha256"
if [[ "$layout" == pp2 ]]; then
    printenv | grep -E '^(MOE_PP_|VLLM_PP_LAYER_PARTITION=|MOE_SCHEDULER_CLS=|MOE_S2_)' | sort >>"$run/launch.env" || true
    echo "effective_pp_backend=${MOE_PP_BACKEND:-segments}" >> "$run/launch.env"
    shopt -s nullglob
    for f in "$base/cuda/"*.py "$base/cuda/"*.cu "$base/cuda/"libboundary*.so "$base/scheduler/"*.py; do
        sha256sum "$f" >> "$run/manifest.sha256"
    done
else
    printenv | grep -E '^(MOE_SCHEDULER_CLS=|MOE_S2_)' | sort >>"$run/launch.env" || true
    if [[ -f "$base/scheduler/deadline.py" || "${MOE_SCHEDULER_CLS:-}" == deadline.* ]]; then
        sha256sum "$base/scheduler/deadline.py" >>"$run/manifest.sha256"
    fi
fi
if [[ -n "${MOE_S2_COSTS:-}" ]]; then sha256sum "$MOE_S2_COSTS" >>"$run/manifest.sha256"; fi
printf '%q ' "${args[@]}" > "$run/command.txt"
nohup bash "$base/launch/observe.sh" "$run" </dev/null >"$run/observer.log" 2>&1 &
exec "${args[@]}"
