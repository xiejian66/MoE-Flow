#!/bin/bash
set -euo pipefail
base=/workspace/moe/high-concurrency-20261211
cd "$base"
MOE_EAGER=0 MOE_PROFILE=1 bash launch/switch.sh A1-ep8-eager-01 A1-ep8-graph-01 ep8
nohup nice -n 15 ionice -c3 bash quant/run-candidate.sh </dev/null >runs/Q1-mse-candidate-start.log 2>&1 &
