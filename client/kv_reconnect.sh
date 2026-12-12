#!/usr/bin/env bash
# Independent 120 s rechecks on the same clean FP8 service after recorded tunnel losses.
set -euo pipefail
q=runs/K1-triton-queue-01
py=$HOME/moe-client/venv/bin/python
attempt=${1:-01}
case "$attempt" in
    01) marker=$q/fp8-long32-recheck.drained ;;
    02) marker=$q/fp8-long32-recheck-02.drained
        test -s "$q/fp8-long32-recheck.drained" ;;
    *) exit 2 ;;
esac
tag=K1-triton-fp8-reconnect-$attempt
run=runs/$tag-kv-long32
original=runs/K1-triton-fp8-raw-01-kv-long32
exec 9>runs/.network-io.lock
flock -x 9
[[ $(<"$q/fp8.ready") == K1-pp2-ta-fp8-clean-01 && ! -e $marker ]]
if [[ ! -s $run/score.json ]]; then
    MOE_DIAGNOSTIC=1 bash client/dev_round.sh "$tag" kv-long32
fi
log=$(mktemp -d "$q/fp8-long32.XXXXXXXX")/drain.jsonl
"$py" client/drain.py "$log"
"$py" - "$original" "$run" <<'PY'
import json,sys,pathlib
original,trial=map(pathlib.Path,sys.argv[1:])
a,b=(json.loads((p/"client-meta.json").read_text()) for p in (original,trial))
for k in ("endpoint","manifest_sha256","clock","sampling","requests","model","protocol_sha256","timeout_s"):
    assert a[k]==b[k],k
assert b["timeout_s"]==120 and b["requests"]==32 and b["workload"]=="diagnostic"
(trial/"reconnect.json").write_text(json.dumps(dict(original=str(original),reason="WSL tunnel failure",
    manifest_sha256=b["manifest_sha256"],timeout_s=b["timeout_s"],retained_primary=True),indent=2)+"\n")
PY
journalctl --user -u moe-h24-stream-20261211.service --since "2026-12-12 12:19:30" --no-pager -o short-iso |
    grep -E "Broken pipe|Started |process exited|failed|Timeout|disconnect|closed" > "$run/wsl-tunnel-journal.txt"
tail -n 1 "$log" > "$marker.tmp"
if [[ $attempt == 02 ]] && ! "$py" - "$run/score.json" <<'PY'
import json,sys
s=json.load(open(sys.argv[1]))
sys.exit(not (s["send_valid"] and s["success"]==s["planned"]==32))
PY
then
    mv "$marker.tmp" "$marker.pending"
    echo "Incomplete or late dispatch. Drain is preserved pending the deployment owner's review."
    exit 0
fi
mv "$marker.tmp" "$marker"
