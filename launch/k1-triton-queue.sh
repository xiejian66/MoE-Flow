#!/usr/bin/env bash
# Run from WSL after the A3 solo trace and the G15 static gateway handoff.
set -euo pipefail
cd "$(dirname "$0")/.."
queue=runs/K1-triton-queue-01
base=/workspace/moe/high-concurrency-20261211
python=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
mkdir -p "$queue"
exec 9>"$queue/runtime.lock"
flock -n 9 || { echo 'K1 runtime queue already running' >&2; exit 1; }

stamp() {
    printf '%s\n' "$2" >"$queue/$1.tmp"
    mv -T "$queue/$1.tmp" "$queue/$1"
}

while_formal_active() {
    while [[ -e runs/.timing-active ]]; do sleep 3; done
}

remote() { bash ops/remote.sh "$@"; }

start_slot() {
    local previous=$1 next=$2 dtype=$3 phase=$4 kv_dtype=auto
    [[ $dtype == fp8 ]] && kv_dtype=fp8_e4m3
    while_formal_active
    (
        flock -x 8
        [[ ! -e runs/.timing-active ]]
        remote "set -eu; cd $base; if ! test -d runs/$next; then MOE_K1_BACKEND=TRITON_ATTN MOE_K1_KV_BYTES=4026531840 bash launch/k1.sh $previous $next $dtype $phase; fi"
        # If SSH disconnected after launch, attach only to the exact resumed service.
        remote "set -eu; cd $base; r=runs/$next; for i in \$(seq 1 240); do if test -s \"\$r/serve.pid\"; then pid=\$(cat \"\$r/serve.pid\"); test \"\$(readlink /proc/\$pid/fd/1)\" = \"$base/\$r/serve.log\"; if curl --max-time 3 -fsS http://127.0.0.1:18102/v1/models >/dev/null; then grep -qx layout=pp2 \"\$r/launch.env\"; grep -qx attention_backend=TRITON_ATTN \"\$r/launch.env\"; grep -qx MOE_K1_KV_DTYPE=$kv_dtype \"\$r/launch.env\"; grep -qx MOE_K1_KV_BYTES=4026531840 \"\$r/launch.env\"; grep -m1 'GPU KV cache size' \"\$r/serve.log\"; exit 0; fi; fi; sleep 3; done; exit 1"
    ) 8>runs/.network-io.lock
}

previous=none
for dtype in bf16 fp8; do
    clean=K1-pp2-ta-$dtype-clean-01
    diag=K1-pp2-ta-$dtype-diag-01
    trace=K1-ta-$dtype-ctx4096-trace-01
    if [[ ! -s "$queue/$dtype.ready" ]]; then
        start_slot "$previous" "$clean" "$dtype" clean
        stamp "$dtype.ready" "$clean"
    fi
    while [[ ! -s "$queue/$dtype.drained" ]]; do sleep 3; done
    for guard in "$queue/$dtype-long32-recheck"*.required; do
        [[ -s "$guard" ]] || continue
        while [[ ! -s "${guard%.required}.drained" ]]; do sleep 3; done
    done
    if [[ ! -s "$queue/$dtype.diagnostic-done" ]]; then
        start_slot "$clean" "$diag" "$dtype" diagnostic
        while_formal_active
        "$python" launch/k0-round.py "$diag" runs/K0-aux-context-pair-input-01/ctx-4096.jsonl "runs/$trace"
        stamp "$dtype.diagnostic-done" "$trace"
    fi
    previous=$diag
done
if [[ ! -s "$queue/aux-stopped" ]]; then
    while_formal_active
    (
        flock -x 8
        [[ ! -e runs/.timing-active ]]
        remote "set -eu; cd $base; if test -e /proc/\$(cat runs/$previous/serve.pid)/fd/1; then bash launch/stop.sh $previous; fi; for i in \$(seq 1 90); do if nvidia-smi -i 2,1 --query-gpu=memory.used --format=csv,noheader,nounits | awk '\$1>30{b=1}END{exit b}'; then exit 0; fi; sleep 1; done; exit 1"
    ) 8>runs/.network-io.lock
    stamp aux-stopped "$previous"
fi
