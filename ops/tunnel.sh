#!/usr/bin/env bash
# Keep the project's fixed loopback tunnel until final recovery.
set -euo pipefail
cd "$(dirname "$0")/.."
unit=moe-h24-stream-20261211
if ! systemctl --user is-active --quiet "$unit.service"; then
  systemd-run --user --collect --unit="$unit" --property=Restart=always --property=RestartSec=2 \
    -- /bin/bash "$PWD/ops/remote.sh" --tunnel -L 127.0.0.1:18000:127.0.0.1:8000
fi
for ((i=0;i<20;i++)); do
  if curl --noproxy '*' -fsS --max-time 4 http://127.0.0.1:18000/state; then exit 0; fi
  sleep 1
done
exit 1
