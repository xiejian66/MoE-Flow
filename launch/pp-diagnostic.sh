#!/usr/bin/env bash
# Run on the server after the native PP2 pair has drained.
set -euo pipefail
previous=${1:?previous PP2 run id}
next=${2:?diagnostic PP2 run id}
base=/workspace/moe/high-concurrency-20261211
cd "$base"
[[ "$next" =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]]
if [[ "$previous" != none ]]; then
    grep -qx 'layout=pp2' "runs/$previous/launch.env"
fi
export MOE_EAGER=0 MOE_PROFILE=1 MOE_DIAG_KV=1
if [[ -n "${MOE_K1_KV_DTYPE:-}" ]]; then export MOE_EAGER="${MOE_K1_EAGER:-0}"; fi
export MOE_PP_MODE=native MOE_PP_SAMPLES_PER_PHASE=3
export MOE_PP_TRACE_DIR="$base/runs/$next/pp-rows"
export MOE_PP_SAMPLE_DIR="$base/runs/$next/pp-samples"
export MOE_PP_STAGE_DIR="$base/runs/$next/pp-stage-events"
export MOE_SCHEDULER_CLS=deadline.AsyncBudgetScheduler
unset MOE_S2_COSTS MOE_S2_FIXED_PREFILL
exec bash launch/switch.sh "$previous" "$next" pp2
