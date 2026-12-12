#!/usr/bin/env bash
# A short, auxiliary-only developer profiling pass from the user's WSL host.
set -euo pipefail
id=${1:?unique diagnostic client run ID}
[[ "$id" =~ ^[A-Za-z0-9_-]+$ ]]
manifest=runs/A5-trace-plan/A5-PP2-concurrent12.jsonl
steps=40
ports=(18102)
expected=12
case ${2:-aux} in
    aux) ;;
    aligned)
        manifest=runs/A5-trace-plan/A5-trace-aligned.jsonl
        steps=4
        ports=(18101 18102)
        expected=2
        ;;
    *) exit 2 ;;
esac
run=runs/$id
exec 8>runs/.network-io.lock
flock -x 8
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
"$py" ops/trace_round.py "$manifest" "$run" --ports "${ports[@]}" --steps "$steps"
"$py" - "$manifest" "$run" "$steps" "$expected" <<'PY'
import hashlib,json,sys
from pathlib import Path
manifest,run=map(Path,sys.argv[1:3])
steps,n=map(int,sys.argv[3:])
devel=[json.loads(line) for line in manifest.read_text().splitlines()]
result=[json.loads(line) for line in (run/"client.jsonl").read_text().splitlines()]
expected=[r["request_id"] for r in devel]
observed=[r["request_id"] for r in result]
if (len(expected)!=n or sorted(observed)!=sorted(expected) or
        any(r["status"]!="success" or not r["done"] for r in result)):
    raise RuntimeError("incomplete auxiliary diagnostic; retain client.jsonl")
report=dict(input_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),verified_client_ids=observed,
            profiler_iterations=steps,all_requests_successful=True)
(run/"checked-client.json").write_text(json.dumps(report,indent=2)+"\n")
PY
