"""Join actual FlashAttention GPU kernels to pure-decode PP batches and KV usage."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

from pp_overlap import execution_scopes, find_one, load_rows
from replica_timeline import intersect, kernel_type, merge, read_kineto, union_ns
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"eval"))
from score import percentile


def cohort(run,client,out):
    left=load_rows(client/"initial-state.jsonl")[-1]["state"]["server_us"]
    right=load_rows(client/"final-state.jsonl")[-1]["state"]["server_us"]
    completions=load_rows(client/"replay/client.jsonl")
    ids={r["request_id"] for r in completions}
    commits={}
    for path in run.glob("tokens-*.jsonl"):
        for row in load_rows(path):
            rid=row["request_id"]
            if rid in ids and left<=row["server_end_us"]<=right:
                if rid in commits:
                    raise ValueError("duplicate completed request in the same cohort")
                commits[rid]=row["token_times_us"]
    if set(commits)!=ids or any(len(ts)!=512 for ts in commits.values()):
        raise ValueError("expected complete 512-token streams from this PP2 service")
    active_lo=max(ts[0] for ts in commits.values())
    active_hi=min(ts[-1] for ts in commits.values())
    armed=json.loads((client/"armed.json").read_text())
    if not active_lo<=armed["arm_request_us"]<=active_hi:
        raise ValueError("eight streams were not simultaneously emitting tokens when profiling began")
    paths=[find_one(run/"trace",f"{client.name}_dp0_pp{s}_*.gz") for s in (0,1)]
    local=out/client.name
    local.mkdir()
    kernels=read_kineto(paths,local)
    results=[]
    for s in (0,1):
        data=load_rows(find_one(run/"pp-stage-events",f"forward-{s}-*.jsonl"))
        scopes=execution_scopes(paths[s],s,data)
        aten=merge([(a,b) for a,b,rank,_,_,name in kernels if rank==s and
                    (kernel_type(name)=="attention" or ("flashinfer::" in name.lower() and
                     any(tag in name.lower() for tag in ("decodewith","prefillwith"))))])
        if not aten:
            raise ValueError("no attention kernels captured")
        for step,(row,start,end) in scopes.items():
            if row["prefill_rows"]!=0 or row["decode_rows"]==0:
                continue
            if not (active_lo<=row["host_begin_us"] and row["host_end_us"]<=active_hi):
                continue
            if not all(any(rid.startswith("chatcmpl-"+i+"-") for i in ids) for rid,_,_ in row["schedule"]):
                raise ValueError("foreign stream found in an isolated PP2 stage")
            attention=union_ns(intersect(aten,[(start,end)]))/1e6
            results.append(dict(cohort=client.name,stage=s,step=step,batch_id=row["batch_id"],
                graph=row["graph_mode"],logical=row["decode_rows"],physical=row["physical_rows"],
                min_context=min(n for _,n,_ in row["schedule"]),max_context=max(n for _,n,_ in row["schedule"]),
                attention_ms=attention,forward_ms=row["forward_ms"],gpu_scope_ms=(end-start)/1e6))
    if not all(any(r["stage"]==s and r["attention_ms"]>0 for r in results) for s in (0,1)):
        raise ValueError("missing stage attention inside matched, live decode")
    steps=[r for p in run.glob("steps-*.jsonl") for r in load_rows(p) if left<=r["server_us"]<=right]
    stream_delays=[]
    for client_row in completions:
        rid=client_row["request_id"]
        ts=commits[rid]
        live=[b-a for a,b in zip(ts,ts[1:]) if active_lo<=a<=b<=active_hi]
        visible=[c["at_us"] for c in client_row["chunks"] if c["text"]]
        stream_delays.append(dict(request_id=rid,input_tokens=client_row["input_tokens"],
            server_full_itl_p95_us=percentile([b-a for a,b in zip(ts,ts[1:])]),
            server_all_eight_active_itl_p95_us=percentile(live),live_intervals=len(live),
            wsl_full_visible_chunk_gap_p95_us=percentile([b-a for a,b in zip(visible,visible[1:])])))
    pressure=dict(kv_peak=max(r["kv_usage"] for r in steps),
                  preemptions=sum(r["preemptions"] for r in steps),
                  queue_peak=max(r["waiting"] for r in steps),all_streams_emitting_ms=(active_hi-active_lo)/1000,
                  all_streams_interval_server_us=[active_lo,active_hi],
                  scored_scope_count=len(results),input_lengths=sorted(r["input_tokens"] for r in completions),
                  diagnostic_stream_delays=stream_delays)
    return results,pressure


def main(service,short,long,out,long_service=None,labels=("short","long")):
    out.mkdir(parents=True,exist_ok=False)
    a,pa=cohort(service,short,out)
    b,pb=cohort(long_service or service,long,out)
    pa["service"]=service.name
    pb["service"]=(long_service or service).name
    with (out/"decode-attention.csv").open("x",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=a[0].keys());w.writeheader();w.writerows(a+b)
    buckets=defaultdict(lambda:defaultdict(list))
    for r in a+b:
        buckets[(r["stage"],r["graph"],r["logical"],r["physical"])][r["cohort"]].append(r)
    matched=[]
    for (stage,graph,n,physical),by in sorted(buckets.items()):
        if len(by)!=2:
            continue
        rec=dict(stage=stage,graph=graph,logical=n,physical=physical)
        for key,name in zip(labels,(short.name,long.name)):
            rows=by[name]
            rec[key]={"steps":len(rows),"attention_median_ms":median(r["attention_ms"] for r in rows),
                      "forward_median_ms":median(r["forward_ms"] for r in rows),
                      "median_attention_fraction":median(r["attention_ms"]/r["forward_ms"] for r in rows)}
        matched.append(rec)
    (out/"comparison.json").write_text(json.dumps({labels[0]:pa,labels[1]:pb,"matched":matched},indent=2)+"\n")
    if {r["stage"] for r in matched}!={0,1}:
        raise ValueError("the two cohorts have no common decode shape on one or both stages")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("service","short","long","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--long-service",type=Path,help="identically configured restarted PP2 for the long cohort")
    p.add_argument("--labels",nargs=2,default=("short","long"),help="cohort labels in the comparison")
    a=p.parse_args();main(a.service,a.short,a.long,a.out,a.long_service,a.labels)
