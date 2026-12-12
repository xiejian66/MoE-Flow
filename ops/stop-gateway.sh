#!/usr/bin/env bash
set -euo pipefail
id=${1:?run ID}
[[ "$id" =~ ^[a-zA-Z0-9_-]+$ ]]
pid=$(cat "runs/$id/gateway.pid")
[[ "$pid" =~ ^[0-9]+$ && -e /proc/$pid/cmdline ]]
tr '\0' '\n' < "/proc/$pid/cmdline" | grep -Fxq "runs/$id/routes.jsonl"
kill -TERM "$pid"
for ((i=0; i<100; i++)); do
  if [[ ! -r /proc/$pid/stat ]] || [[ $(cut -d' ' -f3 "/proc/$pid/stat") == Z ]]; then exit 0; fi
  sleep .1
done
echo "gateway $id did not exit" >&2
exit 1
