#!/usr/bin/env bash
set -euo pipefail
old=${1:?previous PP2 run or none}
next=${2:?new PP2 run}
precision=${3:?bf16 or fp8}
round=${4:?clean or diagnostic}
cd /workspace/moe/high-concurrency-20261211
case "$precision" in
    bf16) export MOE_K1_KV_DTYPE=auto;;
    fp8) export MOE_K1_KV_DTYPE=fp8_e4m3;;
    *) exit 2;;
esac
[[ "${MOE_K1_EAGER:-0}" =~ ^[01]$ ]] || exit 2
export MOE_EAGER="${MOE_K1_EAGER:-0}" MOE_PROFILE=1 MOE_DIAG_KV=1 MOE_PP_MODE=native
export MOE_BATCH=1024 MOE_SEQS=64 MOE_GPU_MEM=0.90 MOE_PP_CARDS=2,1 MOE_PORT=18102
unset MOE_PP_LAYERS VLLM_PP_LAYER_PARTITION MOE_PP_ROUTE_REQUEST MOE_CAPTURE_ROUTES
unset MOE_PP_STAGE_DIR MOE_PP_TRACE_DIR MOE_PP_SAMPLE_DIR MOE_SCHEDULER_CLS MOE_S2_COSTS MOE_S2_FIXED_PREFILL
case "$round" in
    clean) bash launch/switch.sh "$old" "$next" pp2;;
    diagnostic) bash launch/pp-diagnostic.sh "$old" "$next";;
    *) exit 2;;
esac
for ((attempt=0;attempt<210;attempt++)); do
    if [[ -s "runs/$next/serve.pid" ]]; then
        pid=$(cat "runs/$next/serve.pid")
        if [[ ! -e "/proc/$pid/fd/1" ]]; then
            tail -n 18 "runs/$next/serve.log" >&2
            exit 1
        fi
        if curl -fsS -m 2 http://127.0.0.1:18102/health >/dev/null 2>&1; then
            grep -m1 'GPU KV cache size' "runs/$next/serve.log"
            exit 0
        fi
    fi
    sleep 3
done
echo "$next did not reach HTTP readiness within 630 seconds" >&2
exit 1
