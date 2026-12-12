#!/usr/bin/env bash
# Checkpoint remote logs until the experiment owner completes the final collection.
set -eu
cd "$(dirname "$0")/.."
exec 9>runs/.collect.lock
flock -w 120 9 || exit 1
while [[ ! -e runs/.collection-complete ]]; do
  if [[ -e runs/.timing-active ]]; then
    sleep 15
    continue
  fi
  if bash ops/recover.sh; then
    date --iso-8601=seconds > runs/.last-collection
  else
    echo "collection retry $(date --iso-8601=seconds)" >&2
  fi
  sleep 60
done
bash ops/recover.sh
