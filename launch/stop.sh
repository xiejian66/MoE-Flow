#!/bin/bash
# Graceful stop only when the recorded process still owns this vLLM run log.
set -euo pipefail
cd /workspace/moe/high-concurrency-20261211
run=$(realpath -e "runs/${1:?run id}")
pid=$(cat "$run/serve.pid")
[[ "$pid" =~ ^[0-9]+$ ]]
[[ "$(readlink "/proc/$pid/fd/1")" = "$run/serve.log" ]]
tr '\0' '\n' <"/proc/$pid/cmdline" | grep -qx serve
kill -TERM "$pid"
