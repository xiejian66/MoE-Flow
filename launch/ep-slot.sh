#!/usr/bin/env bash
# WSL slot handoff after the previous client's explicit drain. Route probes run in their own service.
set -euo pipefail
cd "$(dirname "$0")/.."
old=${1:?previous service id}
next=${2:?next service id}
layout=${3:?ep6, ep7, or ep8}
kind=${4:?routes or clean}
weights=${5:-w4}
base=/workspace/moe/high-concurrency-20261211
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
[[ "$old" =~ ^[A-Za-z0-9][A-Za-z0-9_-]+$ && "$next" =~ ^[A-Za-z0-9][A-Za-z0-9_-]+$ ]]
[[ "$layout" =~ ^ep[678]$ && "$kind" =~ ^(routes|clean)$ ]]
[[ "$old" != "$next" ]]
case "$weights" in
    w4) model=$base/qwen-experts-w4 ;;
    bf16) model=/workspace/moe/models/Qwen3-30B-A3B-Instruct-2507 ;;
    *) exit 2 ;;
esac
routes=0
repack=0
if [[ "$kind" == routes ]]; then
    routes=1
    if [[ "$weights" == w4 ]]; then repack=1; fi
fi
dir=runs/$next-handoff
mkdir -p "$dir"
exec 9>runs/.client-queue.lock
flock -x 9
exec 8>runs/.network-io.lock
flock -x 8
[[ ! -e runs/.timing-active ]]
remote() { bash ops/remote.sh "$@"; }
date -Is
if [[ "$old" != none ]] && ! remote "test -d $base/runs/$next"; then
    # Check the gateway after acquiring both locks, before the previous PID receives TERM.
    log="$dir/outgoing-$(date +%s).jsonl"
    "$py" client/drain.py "$log"
    "$py" -c 'import json,sys; st=json.loads(open(sys.argv[1]).readlines()[-1])["state"]; assert st["policy"]=="static" and [r["name"] for r in st["replicas"]]==["main"]' "$log"
fi
remote "set -eu; cd $base; if ! test -e runs/$next; then MOE_EAGER=0 MOE_PROFILE=1 MOE_DIAG_KV=1 MOE_DIAG_REPACK=$repack MOE_CAPTURE_ROUTES=$routes bash launch/switch.sh $old $next $layout $model; fi"
remote "set -eu; cd $base; r=runs/$next; for i in \$(seq 1 300); do
    if test -s \"\$r/serve.pid\"; then
        pid=\$(cat \"\$r/serve.pid\")
        test \"\$(readlink /proc/\$pid/fd/1)\" = \"$base/\$r/serve.log\" || { tail -n 20 \"\$r/serve.log\"; exit 2; }
        if curl --max-time 3 -fs http://127.0.0.1:18101/v1/models >/dev/null; then
            grep -qx layout=$layout \"\$r/launch.env\"
            grep -qx port=18101 \"\$r/launch.env\"
            grep -Fq 'vllm serve $model ' \"\$r/command.txt\"
            if grep -q -- '--enforce-eager' \"\$r/command.txt\"; then exit 2; fi
            if test '$kind' = routes; then
                grep -q -- '--enable-return-routed-experts' \"\$r/command.txt\"
            else
                grep -q -- '--disable-prefix-caching' \"\$r/command.txt\"
            fi
            grep -m1 'GPU KV cache size' \"\$r/serve.log\"
            exit 0
        fi
    fi
    sleep 3
done; exit 1"
if [[ ! -s "$dir/ready" ]]; then
    "$py" client/drain.py "$dir/pre-$(date +%s).jsonl"
    curl --max-time 6 -fsS http://127.0.0.1:18000/state |
        "$py" -c 'import json,sys; st=json.load(sys.stdin); assert st["policy"]=="static" and [r["name"] for r in st["replicas"]]==["main"]'
    date -Is > "$dir/ready"
fi
if [[ "$kind" == routes ]]; then
    probe=runs/$next-request
    if [[ ! -s "$probe/response.json" ]]; then
        "$py" engine/capture_route.py "$probe"
    fi
    "$py" client/drain.py "$dir/post-$(date +%s).jsonl"
    mkdir -p "runs/$next"
    rsync -rltz --timeout=60 --partial-dir=.rsync-partial --exclude='*.pid' \
        -e 'bash ops/rsync-ssh.sh' "moe:$base/runs/$next/" "runs/$next/"
    PYTHONPATH="$HOME/moe-client/runtime-libs${PYTHONPATH:+:$PYTHONPATH}" \
        "$py" engine/routes.py "$probe/response.json" "runs/$next" "$probe/hist.json" \
        --tokenizer "$HOME/moe-client/tokenizer/tokenizer.json"
    "$py" -c 'import json,sys; h=json.load(open(sys.argv[1])); assert h["request_expert_M_by_actual_source_step"] and h["token_examples"] and len(h["rank_expert_assignments_total"])==int(sys.argv[2][-1]); print(h["routing_shape"],h["rank_expert_assignments_total"])' "$probe/hist.json" "$layout"
fi
date -Is | tee "$dir/complete"
