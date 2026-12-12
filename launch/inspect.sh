#!/bin/bash
set -euo pipefail
d=/tmp/moe-runtime-source
mkdir -p "$d"
bash launch/ssh-vast.sh 'cd /workspace/moe/venv/lib/python3.12/site-packages/vllm && tar -czf - model_executor/layers/quantization/compressed_tensors model_executor/models/qwen3_moe.py v1/core/sched/scheduler.py v1/engine/output_processor.py entrypoints/serve/engine/serving.py' | tar -xzf - -C "$d"
cd "$d"
ls model_executor/layers/quantization/compressed_tensors
grep -nE 'process_outputs|new_token_ids|engine_core_output|external_req_id' v1/engine/output_processor.py | tail -70
grep -nE 'compressed|weight_packed|w13_weight|w13_qweight|g_idx' model_executor/layers/quantization/compressed_tensors/*/*.py | grep -iE 'w4a16|wna16' | head -60
