#!/usr/bin/env bash
# On the remote host, from the directory containing gateway/serve.py.
set -euo pipefail
id=${1:?supply a unique run ID}; shift
[[ "$id" =~ ^[a-zA-Z0-9_-]+$ ]]
mkdir -p runs
mkdir "runs/$id"
# A streaming request holds both a downstream and an upstream socket.
soft=$(ulimit -Sn)
hard=$(ulimit -Hn)
target=8192
if [[ $hard != unlimited && $hard -lt $target ]]; then target=$hard; fi
if [[ $soft != unlimited && $soft -lt $target ]]; then ulimit -Sn "$target"; fi
printf 'before=%s\nafter=%s\nhard=%s\n' "$soft" "$(ulimit -Sn)" "$hard" > "runs/$id/nofile.txt"
python=/workspace/moe/venv/bin/python
cmd=("$python" -u gateway/serve.py --log "runs/$id/routes.jsonl" "$@")
printf '%q ' "${cmd[@]}" > "runs/$id/command.sh"
sha256sum gateway/serve.py > "runs/$id/code.sha256"
cp gateway/serve.py "runs/$id/serve.py"
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
    if [[ ${args[i]} == --calibration ]]; then
        cp -- "${args[i+1]}" "runs/$id/calibration.json"
        sha256sum "runs/$id/calibration.json" >> "runs/$id/code.sha256"
    fi
done
nohup "${cmd[@]}" >"runs/$id/gateway.log" 2>&1 </dev/null &
echo "$!" > "runs/$id/gateway.pid"
