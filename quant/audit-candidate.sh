#!/bin/bash
set -euo pipefail
cd /workspace/moe/high-concurrency-20261211
out=runs/Q1-mse-full-01
target=qwen-experts-w4-mse
until [[ -f "$target/conversion.json" ]]; do sleep 2; done
source /workspace/moe/venv/bin/activate
nice -n 10 python quant/final_audit.py /workspace/moe/models/Qwen3-30B-A3B-Instruct-2507 "$target" "$out/checkpoint-audit.partial.json"
mv "$out/checkpoint-audit.partial.json" "$out/checkpoint-audit.json"
cp "$target/conversion.json" "$out/conversion.json"
cp "$target/config.json" "$out/config.json"
cp "$target/model.safetensors.index.json" "$out/model.safetensors.index.json"
date -Iseconds > "$out/audit-end.txt"
