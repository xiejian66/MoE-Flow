#!/bin/bash
set -euo pipefail
cd /workspace/moe/high-concurrency-20261211
mkdir runs/Q1-mse-layer-01
exec >runs/Q1-mse-layer-01/convert.log 2>&1
source /workspace/moe/venv/bin/activate
src=/workspace/moe/models/Qwen3-30B-A3B-Instruct-2507
python quant/convert.py "$src" layer0-w4-mse --first-layer --method mse --threads 2
python quant/compare_layer.py "$src" layer0-w4 layer0-w4-mse >runs/Q1-mse-layer-01/paired-layer.json
cp layer0-w4-mse/conversion.json runs/Q1-mse-layer-01/layer0.json
