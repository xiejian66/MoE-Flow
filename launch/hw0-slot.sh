#!/usr/bin/env bash
# WSL only. Claim the full-host slot once the coordinator has released the final EP8 service.
set -euo pipefail
cd "$(dirname "$0")/.."
id=${1:?unique HW0 run id}
[[ "$id" =~ ^HW0-refresh-[0-9]+$ ]]
base=/workspace/moe/high-concurrency-20261211
old=A0-ep8-graph-01
[[ $(<runs/ep-sequence-01/A0.drained) == "$old" ]]
exec 9>runs/.client-queue.lock
flock -x 9
exec 8>runs/.network-io.lock
flock -x 8
[[ ! -e runs/.timing-active ]]
remote() { bash ops/remote.sh "$@"; }
dir="runs/$id-handoff"
mkdir -p "$dir"
remote "set -eu; cd $base; sha256sum engine/pcie_probe.py launch/hw0-refresh.sh moe-ep-topology-study/straggler/isolation_probe.py cuda/{check_bitmap.py,check_boundary.py,pp_codec.py,libboundary.so,libboundary_rows.so}" > "$dir/remote.sha256"
grep -v '\.so$' "$dir/remote.sha256" | sha256sum -c -
grep '^16fd39b30e25.*  cuda/libboundary.so$' "$dir/remote.sha256"
grep '^66dbaa0904ee.*  cuda/libboundary_rows.so$' "$dir/remote.sha256"
address=$(remote "set -eu; cd $base; if test -d runs/$id; then echo resumed; elif test -e /proc/\$(cat runs/$old/serve.pid)/fd/1; then echo serving; else echo idle; fi")
if [[ $address == serving ]]; then
    "${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}" client/drain.py "$dir/before-$(date +%s).jsonl"
    remote "set -eu; cd $base; bash launch/stop.sh $old"
fi
remote "set -eu; cd $base; r=runs/$id
if ! test -d \$r; then
    for i in \$(seq 1 100); do
        if nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '\$1>30{busy=1}END{exit busy||NR!=8}'; then
            nohup bash launch/hw0-refresh.sh $id </dev/null >runs/$id.launch.log 2>&1 &
            break
        fi
        sleep 1
    done
fi
for i in \$(seq 1 300); do
    if test -s \$r/exit; then cat \$r/exit; exit 0; fi
    if test -s \$r/refresh.pid && ! test -e /proc/\$(cat \$r/refresh.pid)/fd/1; then break; fi
    if test \$i -gt 6 && ! test -d \$r; then break; fi
    sleep 3
done
echo incomplete"
mkdir -p "runs/$id"
rsync -rltz --timeout=90 --partial-dir=.rsync-partial -e 'bash ops/rsync-ssh.sh' \
    "moe:$base/runs/$id/" "runs/$id/"
[[ $(<"runs/$id/exit") == 0 ]]
remote "set -eu; nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits" > "$dir/after.csv"
awk -F, '$3>30{busy=1} END{exit busy||NR!=8}' "$dir/after.csv"
date -Is > "$dir/complete"
