"""Audit K0 EP model scopes inside eight simultaneously emitting streams on one server clock."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys

from replica_timeline import kernel_type, union_ns

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"eval"))
from score import percentile


def load(path):
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                yield json.loads(line)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank_scopes(path, rank, wall_interval):
    with gzip.open(path,"rt",encoding="utf-8") as f:
        trace=json.load(f)
    base=trace["baseTimeNanoseconds"]
    scopes=defaultdict(list)
    batches={}
    kernels=[]
    for event in trace["traceEvents"]:
        category=event.get("cat")
        if category not in ("gpu_user_annotation","kernel") or event.get("ph")!="X":
            continue
        start=base+round(event["ts"]*1000)
        end=start+round(event["dur"]*1000)
        if category=="gpu_user_annotation":
            hit=re.fullmatch(r"execute_context_0\(0\)_generation_(\d+)\((\d+)\)",event["name"])
            if hit:
                key=event["args"]["External id"]
                scopes[key].append((start,end))
                batches[key]=tuple(map(int,hit.groups()))
        else:
            if event["args"].get("device",event["pid"])!=rank:
                raise ValueError("physical trace map disagrees with Kineto index")
            kernels.append((start,end,kernel_type(event["name"])))
    rows=[]
    for key, intervals in scopes.items():
        start=min(a for a,_ in intervals)
        end=max(b for _,b in intervals)
        if not wall_interval[0]<=start<=end<=wall_interval[1]:
            continue
        pieces=defaultdict(list)
        for a,b,kind in kernels:
            if b>start and a<end:
                pieces[kind].append((max(a,start),min(b,end)))
        attn=union_ns(pieces["attention"])
        c=pieces["collective / transport"]
        if attn<=0 or len(c)!=96:
            raise ValueError(f"expected attention and 48 collective pairs in {path}, saw {attn} ns and {len(c)}")
        other=[v for k,seq in pieces.items() if k!="collective / transport" for v in seq]
        rows.append(dict(rank=rank,external_id=key,requests=batches[key][0],decode_rows=batches[key][1],
                         start_ns=start,end_ns=end,scope_ms=(end-start)/1e6,
                         attention_ms=attn/1e6,transport_ms=union_ns(c)/1e6,
                         transport_only_ms=(union_ns(other+c)-union_ns(other))/1e6,
                         attention_fraction=attn/(end-start)))
    return sorted(rows,key=lambda r:r["start_ns"])


def summarize(run, diagnostic, length):
    before=list(load(diagnostic/"initial-state.jsonl"))[-1]["state"]["server_us"]
    after=list(load(diagnostic/"final-state.jsonl"))[-1]["state"]["server_us"]
    arm=json.loads((diagnostic/"armed.json").read_bytes())
    if arm["service"]!=run.name or arm["prefix"]!=diagnostic.name:
        raise ValueError("mismatched diagnostic")
    clients=list(load(diagnostic/"replay/client.jsonl"))
    ids={f"k0-ep-ctx{length}-{i}" for i in range(8)}
    if ({r["request_id"] for r in clients}!=ids or len(clients)!=8 or
            any(r["status"]!="success" or r["usage"]["completion_tokens"]!=512 for r in clients)):
        raise ValueError("incomplete or foreign requests in K0 capture")
    commits=[r for f in run.glob("tokens-*.jsonl") for r in load(f)
             if before<=r["server_end_us"]<=after]
    if (len(commits)!=8 or {r["request_id"] for r in commits}!=ids or
            any(len(r["token_times_us"])!=512 for r in commits)):
        raise ValueError("expected eight completed isolated requests on the engine")
    start=max(r["token_times_us"][0] for r in commits)
    end=min(r["token_times_us"][-1] for r in commits)
    if not start<=arm["arm_request_us"]<=arm["armed_us"]<=end:
        raise ValueError("profiler was not armed during eight simultaneous decodes")
    m0,m1=arm["host_monotonic_ns"]
    wall=(start*1000+arm["host_wall_ns"]-m0,end*1000+arm["host_wall_ns"]-m1)
    env=dict(l.split("=",1) for l in (run/"launch.env").read_text().splitlines())
    cards=list(map(int,env["physical_cards"].split(",")))
    uuids=env["CUDA_VISIBLE_DEVICES"].split(",")
    log=(run/"serve.log").read_text(encoding="utf-8",errors="replace")
    pid_rank={int(pid):int(rank) for rank,pid in re.findall(r"\(EngineCore_DP(\d+) pid=(\d+)\)",log)}
    steps=[r for path in run.glob("steps-*.jsonl") for r in load(path)
           if before<=r["server_us"]<=after]
    latest={pid_rank[int(pid)]:r for pid,r in arm["latest"].items()}
    if sum(r["decode_requests"] for r in latest.values())!=8:
        raise ValueError("arm-time batches did not span eight requests")
    scopes, sources=[], []
    for rank,(physical,uuid) in enumerate(zip(cards,uuids)):
        path,=(run/"trace").glob(f"{diagnostic.name}_dp{rank}_pp0_*.pt.trace.json.gz")
        batch=latest.get(rank,{}).get("decode_requests",0)
        rows=rank_scopes(path,rank,wall)
        if any(row["requests"]!=batch for row in rows) or (batch and not rows):
            raise ValueError(f"EP active rank {rank} scope mismatch")
        for row in rows:
            scopes.append(dict(diagnostic=diagnostic.name,physical=physical,uuid=uuid,**row))
        sources.append(dict(rank=rank,physical=physical,uuid=uuid,file=path.as_posix(),
                            sha256=digest(path),active_requests=batch,decode_scopes=len(rows)))
    observations=[]
    for r in commits:
        times=r["token_times_us"]
        gaps=[b-a for a,b in zip(times,times[1:]) if start<=a<=b<=end]
        observations.append(dict(request_id=r["request_id"],n=len(gaps),p95_us=percentile(gaps)))
    group=defaultdict(list)
    for row in scopes:
        group[row["requests"]].append(row)
    by_batch={n:dict(n_scopes=len(rows),n_ranks=len({r["rank"] for r in rows}),
                     **{k:median(r[k] for r in rows) for k in
                        ("scope_ms","attention_ms","attention_fraction","transport_ms","transport_only_ms")})
              for n,rows in group.items()}
    return dict(service=run.name,diagnostic=diagnostic.name,input_tokens=sorted(r["input_tokens"] for r in clients),
                arm_server_us=arm["arm_request_us"],eight_live_server_us=[start,end],
                host_clock_bracket_ns=m1-m0,preemptions=sum(r["preemptions"] for r in steps),
                peak_kv_fraction=max(r["kv_usage"] for r in steps),peak_waiting=max(r["waiting"] for r in steps),
                prompt_tokens=sum(r["prompt_tokens"] for r in commits),
                scheduled_prefill_rows=sum(r["prefill_rows"] for r in steps),
                scopes_by_requests=by_batch,ranks=sources,diagnostic_token_gaps=observations),scopes


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for label in ("run","short","long","out"):
        p.add_argument(label,type=Path)
    a=p.parse_args()
    short,s=summarize(a.run,a.short,128)
    long,l=summarize(a.run,a.long,4096)
    paired=sorted(short["scopes_by_requests"].keys() & long["scopes_by_requests"].keys())
    if not paired:
        raise ValueError("no common active batch size")
    a.out.mkdir(exist_ok=False)
    with (a.out/"decode-scopes.csv").open("x",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=s[0].keys())
        w.writeheader()
        w.writerows(s+l)
    result=dict(short=short,long=long,matched_request_counts_per_rank=paired,
                scope="Medians over per-rank GPU execute_context decode intervals during all eight live streams. "
                      "Idle DP ranks lack request annotations. Transport includes waits. Diagnostic token gaps include profiling.")
    (a.out/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
