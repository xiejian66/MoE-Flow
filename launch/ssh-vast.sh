#!/bin/bash
# Reuse the handoff host, proxy, keepalive and authentication verified by the coordinator.
exec bash "$(dirname "$0")/../ops/remote.sh" "$@"
