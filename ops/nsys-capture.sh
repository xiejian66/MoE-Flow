#!/usr/bin/env bash
# In an instrumented development service, bracket a short period of WSL traffic.
set -euo pipefail
cd /workspace/moe/high-concurrency-20261211
id=${1:?instrumented service run ID}
duration=${2:-6}
[[ "$id" =~ ^[A-Za-z][A-Za-z0-9_-]+$ && "$duration" =~ ^[1-9][0-9]?$ ]]
report="$PWD/runs/$id/model-timeline"
[[ ! -e "$report.nsys-rep" ]]
nsys start --session="$id" --sample=none --cpuctxsw=none --output="$report"
sleep "$duration"
nsys stop --session="$id"
nsys export --type=sqlite --output="$report.sqlite" "$report.nsys-rep"
