#!/bin/bash
set -euo pipefail
cd /workspace/moe/high-concurrency-20261211
source /workspace/moe/venv/bin/activate
src=/workspace/moe/models/Qwen3-30B-A3B-Instruct-2507
python quant/convert.py "$src" layer0-w4 --first-layer
python quant/convert.py "$src" qwen-experts-w4
