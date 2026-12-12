"""Recover request-level measurements when the WSL clock epoch ended before the final probe."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from assemble import write_rows
from score import index, load, rows_from, score
from transport_audit import audit
from full_progress import full_progress


def recover(run, next_clock, gateway, services, output):
    replay=run/"replay"
    meta=json.loads((replay/"client-meta.json").read_text())
    manifest=Path(meta["command"][1])
    schedule=json.loads((run/"schedule.json").read_text())
    if hashlib.sha256(manifest.read_bytes()).hexdigest()!=meta["manifest_sha256"] or schedule["sha256"]!=meta["manifest_sha256"]:
        raise ValueError("schedule identity differs from the recorded replay")
    clients=index(load(replay/"client.jsonl"))
    if set(clients)!=set(index(load(manifest))):
        raise ValueError("incomplete original client accounting")
    lower=json.loads((run/"clock-before.json").read_text())["probes"][-1]["server_us"]
    upper=json.loads(next_clock.read_text())["probes"][0]["server_us"]
    routes=[]
    last=0
    for r in rows_from(gateway):
        last=max(last,r["server_us"])
        if r["event"]=="route" and lower<=r["server_us"]<upper:
            routes.append(r)
    if last<upper or upper<=lower:
        raise ValueError("archive has not reached the next server-clock boundary")
    admitted=index(routes)
    if not admitted.keys()<=clients.keys():
        raise ValueError("another business cohort overlaps the interrupted replay")
    records=[r for svc in services for p in svc.glob("tokens-*.jsonl") for r in rows_from(p)
             if lower<=r["server_end_us"]<upper]
    tokens=index(records)
    if not tokens.keys()<=clients.keys():
        raise ValueError("unrelated terminal record in the interrupted replay")
    missing_success=[rid for rid,c in clients.items() if c["status"]=="success" and
                     (rid not in tokens or len(tokens[rid]["token_ids"])!=c["usage"]["completion_tokens"])]
    output.mkdir()
    write_rows(output/"routes.jsonl",routes)
    write_rows(output/"tokens.jsonl",records)
    result=score(SimpleNamespace(manifest=manifest,run=replay,start_s=schedule["warmup_s"],
        duration_s=schedule["window_duration_s"],server_start_us=None,tokens=output/"tokens.jsonl",
        lag_limit_ms=20,details=output/"per-request.jsonl"))
    result.update(client_run_id=run.name,mapping="original WSL epoch ended before post-probe; request-level only",
                  original_first_server_us=lower,next_business_preprobe_server_us=upper,next_clock=str(next_clock),
                  route_count=len(routes),tokens_matched=len(tokens),matched_engine=not missing_success and admitted.keys()==tokens.keys(),
                  routed_without_token_record=sorted(admitted.keys()-tokens.keys()),token_record_without_route=sorted(tokens.keys()-admitted.keys()),
                  successful_client_without_matching_tokens=missing_success,drain_confirmed=False,accepted_levels=[])
    for name,data in (("score",result),("interruption-command",sys.argv)):
        (output/(name+".json")).write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    (output/"transport-audit.json").write_text(json.dumps(audit(replay,output),indent=2)+"\n")
    (output/"full-engine-progress.json").write_text(json.dumps(full_progress(output),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","next_clock","gateway","output"): p.add_argument(name,type=Path)
    p.add_argument("services",type=Path,nargs="+")
    a=p.parse_args()
    recover(a.run,a.next_clock,a.gateway,a.services,a.output)
