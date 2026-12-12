#!/usr/bin/env bash
set -eu
[[ "$1" == moe ]]
shift
exec bash "$(dirname "$0")/remote.sh" "$@"
