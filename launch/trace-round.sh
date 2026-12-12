#!/bin/bash
# One local WSL diagnostic replay; consume only a coordinator-assigned slot.
set -euo pipefail
tag=${1:?diagnostic prefix}
shift
[[ $# -gt 0 && "$tag" =~ ^[[:alnum:]][[:alnum:]_-]*$ ]]
for id in "$@"; do [[ "$id" =~ ^[[:alnum:]][[:alnum:]_-]*$ ]]; done
base=/workspace/moe/high-concurrency-20261211
remote_profile() { bash launch/ssh-vast.sh "cd $base && bash launch/profile.sh $1 $tag ${*:2}"; }
remote_profile start "$@"
cleanup() { remote_profile stop "$@"; }
trap 'cleanup "$@"' EXIT
bash client/dev_round.sh "$tag" smoke
