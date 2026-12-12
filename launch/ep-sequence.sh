#!/usr/bin/env bash
# WSL. Start only after the coordinator confirms a drained G16 static single-main gateway.
set -euo pipefail
cd "$(dirname "$0")/.."
q=runs/ep-sequence-01
mkdir -p "$q"
exec 7>"$q/runtime.lock"
flock -xn 7
[[ -s runs/K1-triton-queue-01/aux-stopped ]]
previous=A3-ep6-graph-01

deploy() {
    local next=$1 layout=$2 kind=$3 weights=$4 tag=${1%%-*}
    if [[ ! -s "runs/$next-handoff/complete" ]]; then
        echo "$(date -Is) $previous -> $next"
        bash launch/ep-slot.sh "$previous" "$next" "$layout" "$kind" "$weights"
    fi
    previous=$next
    if [[ $kind == clean ]]; then
        if [[ ! -s "$q/$tag.ready" ]]; then
            printf '%s\n' "$next" > "$q/$tag.ready.tmp"
            mv -T "$q/$tag.ready.tmp" "$q/$tag.ready"
        fi
        [[ $(<"$q/$tag.ready") == "$next" ]]
        while [[ ! -s "$q/$tag.drained" ]]; do sleep 3; done
        [[ $(<"$q/$tag.drained") == "$next" ]]
        echo "$(date -Is) client drained $next"
        if [[ $tag == A2 || $tag == A1 ]]; then
            "${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}" launch/ep-profile.py "$next"
        fi
    fi
}

deploy A3-ep6-routes-01 ep6 routes w4
deploy A2-ep7-routes-01 ep7 routes w4
deploy A2-ep7-clean-02 ep7 clean w4
deploy A1-ep8-routes-01 ep8 routes w4
deploy A1-ep8-clean-02 ep8 clean w4
deploy A0-ep8-routes-01 ep8 routes bf16
deploy A0-ep8-graph-01 ep8 clean bf16
echo "$(date -Is) leaving A0 running for coordinator handoff"
