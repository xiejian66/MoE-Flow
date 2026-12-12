#!/usr/bin/env bash
# Finish existing recordings, then collect the separately identified solo EP6 follow-ups.
set -euo pipefail
exec 9>runs/.client-queue.lock
flock -n -x 9
py=$HOME/moe-client/venv/bin/python
gateway=runs/G14-solo-A3/routes.jsonl
service=runs/A3-ep6-graph-01
until curl -fsS --max-time 6 http://127.0.0.1:18000/state | "$py" -c 'import json,sys; x=json.load(sys.stdin); assert x["policy"]=="static" and [r["name"] for r in x["replicas"]]==["main"]'; do sleep 10; done
# The original .05 workload is owned by its existing WSL transient unit.
while systemctl --user is-active --quiet moe-a3-low-1212-v4.service; do sleep 5; done
low=runs/A3-simple-clean-capacity-r0p05-01
if [[ ! -s $low/clock-after.json ]]; then
    "$py" -c 'import json, pathlib,sys; d=pathlib.Path(sys.argv[1]); assert json.loads((d/"replay/client-meta.json").read_text())["client_boot_id"]==pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip(); assert sum(1 for l in (d/"replay/client.jsonl").open() if l.strip())==27' "$low"
    flock -x runs/.network-io.lock "$py" client/clock_probe.py "$low/clock-after.json" --samples 7
fi
"$py" eval/resume_window.py runs/dev-capacity-v1/r0p05 "$low" "$gateway" "$service"
for pair in 'dev-capacity-v1/r0p5 A3-simple-clean-capacity-r0p5-02' 'dev-pressure-v1/k128 A3-simple-raw-k128-pressure-01'; do
    read -r schedule id <<< "$pair"
    r=runs/$id
    if [[ ! -e $r ]]; then
        "$py" client/window_round.py "runs/$schedule" "$r" --workload development
    fi
    "$py" eval/resume_window.py "runs/$schedule" "$r" "$gateway" "$service"
    "$py" eval/full_progress.py "$r/engine" > "$r/engine/full-engine-progress.json"
done
