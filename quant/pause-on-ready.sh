#!/bin/bash
# Return only when Q1 is suspended (or finished) and the W4 server answers.
set -euo pipefail
port=${1:?port}
cd /workspace/moe/high-concurrency-20261211
for ((i=0;i<600;i++)); do
    if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
        python3 quant/candidate_window.py pause
        exit 0
    fi
    sleep 2
done
python3 quant/candidate_window.py pause
exit 1
