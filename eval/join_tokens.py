"""Join engine commit events by ID/length for per-request metrics without cross-clock timing."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from score import index, load, rows_from, score
from assemble import samples, write_rows


def main(a):
    cs=index(load(a.run/"client.jsonl"))
    # The pre- and post-replay server probes isolate this execution even if
    # WSL and server clocks drift. Per-request intervals stay on their own clock.
    clocks=[json.loads((a.run/n).read_text()) for n in ("clock-before.json","clock-after.json")]
    replay_clock=json.loads((a.run/"client-meta.json").read_text()).get("clock","mono")
    if replay_clock=="time.monotonic_ns//1000":
        replay_clock="mono"
    if {v.get("clock","mono") for v in clocks}!={replay_clock}:
        raise ValueError("WSL clock mismatch between probes and replay")
    lo=clocks[0]["probes"][-1]["server_us"]
    hi=clocks[1]["probes"][0]["server_us"]
    evidence=[]
    for p in a.tokens:
        for r in rows_from(p):
            if r["request_id"] in cs and lo<=r["server_end_us"]<=hi:
                evidence.append(r)
    matched=index(evidence)
    for rid,c in cs.items():
        if c["status"]=="success" and (rid not in matched or
           len(matched[rid]["token_times_us"])!=c["usage"]["completion_tokens"]):
            raise ValueError(f"missing or mismatching engine record for {rid}")
    a.out.mkdir(exist_ok=False,parents=True)
    tokens=a.out/"tokens.jsonl"
    tokens.write_text("".join(json.dumps(r)+"\n" for r in evidence))
    opts=SimpleNamespace(run=a.run,manifest=a.manifest,server_start_us=None,start_s=0,
                         duration_s=a.duration_s,tokens=tokens,lag_limit_ms=a.lag_limit_ms,
                         details=a.out/"per-request.jsonl")
    result=score(opts)
    result.update(client_run_id=a.run.name,tokens_matched=len(matched),alignment="same-ID events between pre/post server probes",
                  server_replay_bracket_us=[lo,hi])
    if a.gateway_log:
        routes=[r for r in rows_from(a.gateway_log) if r["event"]=="route" and lo<=r["server_us"]<=hi]
        admitted=index(routes)
        if not admitted.keys()<=cs.keys():
            raise ValueError("unexpected overlapping workload")
        with a.gateway_log.open(encoding="utf8") as f:
            queue=[r for r in samples(f) if lo-2_000_000<=r["at_us"]<=hi+2_000_000]
        steps=[r for p in a.steps for r in rows_from(p) if lo <= r["server_us"] <= hi]
        write_rows(a.out/"routes.jsonl",routes)
        write_rows(a.out/"steps.jsonl",steps)
        write_rows(a.out/"queue.jsonl",queue)
        (a.out/"join-command.json").write_text(json.dumps(sys.argv,ensure_ascii=False)+"\n")
        result.update(matched_engine=admitted.keys()==matched.keys(),route_count=len(routes),
                      routed_without_token_record=sorted(admitted.keys()-matched.keys()),
                      token_record_without_route=sorted(matched.keys()-admitted.keys()))
    (a.out/"score.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("--tokens",nargs="+",type=Path,required=True)
    p.add_argument("--gateway-log",type=Path)
    p.add_argument("--steps",nargs="*",type=Path,default=[])
    p.add_argument("--duration-s",type=float,required=True)
    p.add_argument("--lag-limit-ms",type=float,default=20)
    p.add_argument("--out",required=True,type=Path)
    main(p.parse_args())
