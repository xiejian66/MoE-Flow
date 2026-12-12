#!/usr/bin/env bash
# Run in the local WSL after the coordinator grants this run the GPU time slot.
set -euo pipefail
tag=${1:?unique run ID prefix}
suite=${2:?smoke, quality, or mixed}
py=${MOE_CLIENT_PY:-$HOME/moe-client/venv/bin/python}
inputs=runs/client-input-v1
run=runs/"$tag"-"$suite"
case "$suite" in
smoke)  manifest=$inputs/smoke.jsonl; workload=smoke ;;
quality) manifest=$inputs/dev-qa.jsonl; workload=quality ;;
quality-short) manifest=$inputs/dev-qa-short.jsonl; workload=quality ;;
quality-aux) manifest=$inputs/dev-qa-aux.jsonl; workload=quality ;;
quality-aux-single) manifest=$inputs/dev-qa-aux-single.jsonl; workload=quality ;;
quality-aux-long) manifest=$inputs/dev-qa-aux-long-reference.jsonl; workload=quality ;;
mixed) manifest=$inputs/dev-mixed-r2.jsonl; workload=development ;;
main-fixed) manifest=$inputs/dev-mixed-r2-main-fixed.jsonl; workload=development ;;
burst) manifest=$inputs/dev-burst-32.jsonl; workload=development ;;
diag-directed) manifest=$inputs/pp-directed-mix.jsonl; workload=diagnostic ;;
kv-long8) manifest=runs/K0-aux-context-pair-input-01/ctx-4096.jsonl; workload=development ;;
kv-long32) manifest=$inputs/dev-kv-aux-32x4096.jsonl; workload=development ;;
s2-training) manifest=$inputs/s2-training-fixed-1024.jsonl; workload=diagnostic ;;
s2-training-low) manifest=$inputs/s2-training-fixed-1024-low.jsonl; workload=diagnostic ;;
codec-preflight) manifest=$inputs/codec-preflight.jsonl; workload=diagnostic ;;
validation-mixed) manifest=runs/validation-input-v1/mixed-96.jsonl; workload=validation ;;
validation-quality) manifest=runs/validation-input-v1/qa-all.jsonl; workload=quality ;;
validation-quality-aux) manifest=runs/validation-input-v1/qa-aux.jsonl; workload=quality ;;
*) exit 2 ;;
esac
if [[ ${MOE_DIAGNOSTIC:-0} == 1 ]]; then workload=diagnostic; fi
if [[ -s $run/client-meta.json && -s $run/clock-before.json && -f $run/client.jsonl ]]; then
    exec "$py" client/finish_dev_round.py "$run" --manifest "$manifest" --workload "$workload"
fi
clockwork=runs/"$tag"-"$suite"-preflight
if [[ -d $clockwork ]]; then clockwork=$clockwork-$(date +%Y%m%dT%H%M%S%N); fi
mkdir "$clockwork"
trap 'rmdir "$clockwork" 2>/dev/null || true' EXIT
for attempt in {1..8}; do
  if curl --noproxy '*' --max-time 8 -fsS http://127.0.0.1:18000/v1/models \
       -o "$clockwork/models-$attempt.json" 2>"$clockwork/models-$attempt.log" &&
     "$py" -c 'import sys,json; assert "qwen" in [m["id"] for m in json.load(sys.stdin)["data"]]' \
       <"$clockwork/models-$attempt.json" 2>>"$clockwork/models-$attempt.log"; then
    break
  fi
  echo "Model discovery failed before $tag-$suite (attempt $attempt)" >&2
  if [[ $attempt == 8 ]]; then exit 1; fi
  sleep 3
done
"$py" client/drain.py "$clockwork/initial-state.jsonl"
"$py" client/clock_probe.py "$clockwork/before.json"
"$py" client/replay.py "$manifest" --clock raw --model qwen --workload "$workload" --out "$run"
mv "$clockwork/before.json" "$run/clock-before.json"
mv "$clockwork/initial-state.jsonl" "$run/initial-state.jsonl"
if [[ -e $clockwork/before.errors.jsonl ]]; then
  mv "$clockwork/before.errors.jsonl" "$run/clock-before.errors.jsonl"
fi
"$py" client/finish_dev_round.py "$run" --manifest "$manifest" --workload "$workload"
