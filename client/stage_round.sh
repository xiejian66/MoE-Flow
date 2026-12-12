#!/usr/bin/env bash
set -eu
manifest=${1:?stage input manifest}
run=${2:?new diagnostic output directory}
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
mkdir "$run"
printf '%q ' "$py" client/pp_calibration.py "$manifest" --out "$run/client.jsonl" > "$run/command.sh"
printf '\n' >> "$run/command.sh"
sha256sum "$manifest" client/replay.py client/pp_calibration.py > "$run/inputs.sha256"
exec 7>runs/.network-io.lock
flock -x 7
"$py" client/drain.py "$run/initial-state.jsonl"
"$py" client/clock_probe.py "$run/clock-before.json"
"$py" client/pp_calibration.py "$manifest" --out "$run/client.jsonl"
"$py" client/drain.py "$run/drain.jsonl"
"$py" client/clock_probe.py "$run/clock-after.json"
