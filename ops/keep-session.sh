#!/usr/bin/env bash
# A foreground WSL client keeps the local experiment session alive across Desktop restarts.
set -eu
cd "$(dirname "$0")/.."
exec 7>runs/.wsl-session.lock
flock -n 7 || exit 0
unit=moe-h24-collect-20261211.service
while [[ ! -e runs/.collection-complete ]]; do
  if ! systemctl --user is-active --quiet moe-h24-stream-20261211.service; then
    bash ops/tunnel.sh || true
  fi
  if ! systemctl --user is-active --quiet "$unit"; then
    systemd-run --user --collect --unit="${unit%.service}" --working-directory="$PWD" /bin/bash "$PWD/ops/collect.sh" || true
  fi
  sleep 15
done
