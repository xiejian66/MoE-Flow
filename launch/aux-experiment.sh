#!/usr/bin/env bash
# Execute one coordinator-assigned, drained PP2 development change on the server.
set -euo pipefail
previous=${1:?idle previous PP2 run id or none}
next=${2:?new auxiliary run id}
variant=${3:?q1, s2-fixed, s2-active, s3-clean, or s3-diagnostic}
base=/workspace/moe/high-concurrency-20261211
cd "$base"
if [[ "$previous" != none ]]; then grep -qx 'layout=pp2' "runs/$previous/launch.env"; fi
export MOE_EAGER=0 MOE_PP_MODE=native MOE_PROFILE=1
export MOE_PORT=18102 MOE_PP_CARDS=2,1 MOE_MAX_LEN=8192 MOE_BATCH=1024 MOE_SEQS=64 MOE_GPU_MEM=0.90
unset MOE_PP_TRACE_DIR MOE_PP_STAGE_DIR MOE_PP_SAMPLE_DIR MOE_PP_SAMPLES_PER_PHASE MOE_PP_BACKEND MOE_PP_POLICY MOE_SCHEDULER_CLS MOE_S2_COSTS MOE_S2_FIXED_PREFILL
unset MOE_PP_LAYERS VLLM_PP_LAYER_PARTITION MOE_CAPTURE_ROUTES MOE_DIAG_REPACK MOE_DIAG_KV MOE_PP_ROUTE_REQUEST
model=$base/qwen-experts-w4
case "$variant" in
    q1)
        [[ $# == 3 ]]
        model=$base/qwen-experts-w4-mse
        ;;
    s2-fixed)
        [[ $# == 4 && "$4" =~ ^(256|512|1024)$ ]]
        export MOE_S2_FIXED_PREFILL="$4" MOE_SCHEDULER_CLS=deadline.AsyncBudgetScheduler
        ;;
    s2-active)
        [[ $# == 4 && "$4" = /* && -s "$4" ]]
        export MOE_S2_COSTS="$4" MOE_SCHEDULER_CLS=deadline.AsyncBudgetScheduler
        ;;
    s3-clean|s3-diagnostic)
        [[ $# == 3 ]]
        export MOE_PP_LAYERS=25,23
        # Match A5-pp2-diag-03 for directly measured forwards. The clean variant
        # retains the original A5 static-router parent and native scheduler.
        if [[ "$variant" == s3-diagnostic ]]; then
            exec bash launch/pp-diagnostic.sh "$previous" "$next"
        fi
        ;;
    *) exit 2;;
esac
exec bash launch/switch.sh "$previous" "$next" pp2 "$model"
