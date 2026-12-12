#!/bin/bash
set -euo pipefail
run=$(realpath -e "$1")
pid=$(cat "$run/serve.pid")
while [[ "$(readlink "/proc/$pid/fd/1" 2>/dev/null || true)" == "$run/serve.log" ]]; do
  nvidia-smi --query-gpu=timestamp,index,uuid,memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits >> "$run/gpus.csv"
  sleep 1
done
