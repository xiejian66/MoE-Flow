"""Compare planned KV demand with the PP service's real startup capacity and full-cohort scheduler observations."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shlex
from full_progress import full_progress
from score import index, load, percentile


def summarize(plan, engine, service):
    inputs = index(load(plan))
    routes = index(load(engine/"routes.jsonl"))
    tokens = index(load(engine/"tokens.jsonl"))
    if set(routes)-inputs.keys() or any(r["replica"]!="aux" for r in routes.values()):
        raise ValueError("observed traffic is outside the planned auxiliary cohort")
    steps = [s for s in load(engine/"steps.jsonl") if s["replica"] == "pp2"]
    score = json.loads((engine/"score.json").read_text())
    capacities = re.findall(r"GPU KV cache size:\s*([\d,]+) tokens", (service/"serve.log").read_text(errors="replace"))
    uniform = sorted({int(v.replace(",","")) for v in capacities})
    pages = []
    for p in sorted(service.glob("kv-blocks-*.jsonl")):
        for r in load(p):
            pages.append(dict(device_uuid=r["device_uuid"],blocks=r["num_blocks"],block_tokens=[g["block_tokens"] for g in r["groups"]],
                              tensor_bytes=sum(r["tensor_bytes"]),layout=r["layout"]))
    args = shlex.split((service/"command.txt").read_text())
    flags = {name:args[args.index(name)+1] for name in ("--gpu-memory-utilization","--kv-cache-memory-bytes",
             "--attention-backend","--kv-cache-dtype","--max-model-len") if name in args}
    usage = [r["kv_usage"] for r in steps]
    return dict(plan=str(plan),service=str(service),launch_settings=flags,observed_devices=pages,
                unified_cache_capacities_tokens=uniform,planned=len(inputs),routed=len(routes),admitted_without_engine=sorted(routes.keys()-tokens.keys()),
                planned_prefill_tokens=sum(r["input_tokens"] for r in inputs.values()),
                planned_output_tokens=sum(r["max_tokens"] for r in inputs.values()),steps=len(steps),
                scheduled_prefill_rows=sum(r["prefill_rows"] for r in steps),scheduled_decode_rows=sum(r["decode_rows"] for r in steps),
                recorded_preemptions=sum(r["preemptions"] for r in steps),peak_running=max((r["running"] for r in steps),default=None),
                peak_waiting=max((r["waiting"] for r in steps),default=None),kv_peak_fraction=max(usage,default=None),
                kv_p95_fraction=percentile(usage),observed_output_tokens=sum(len(r["token_ids"]) for r in tokens.values()),
                finish_reasons=dict(Counter(r["finish_reason"] for r in tokens.values())),passes=score["passes"],complete=score["success"],
                send_valid=score["send_valid"],p95_ttft_us=score["p95_ttft_us"],p95_of_request_chunk_p95_us=score["p95_of_request_chunk_p95_us"],
                progress_over_warmup_and_drain=full_progress(engine))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","engine","service"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    print(json.dumps(summarize(a.plan,a.engine,a.service),indent=2))
