"""Match development replays without assuming a dynamic router picks the same destination."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import subprocess
import sys

from layout_evidence import save
from score import index,load,percentile,rows_from

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"analysis"))
from matched_layout import compare


def table(path,rows):
    if not rows:
        return
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def budget_rows(tag,suite,score,service,limit):
    bounds=score.get("server_replay_bracket_us")
    first,last=(bounds if bounds else (score["server_start_us"],score["server_stop_us"]))
    files=sorted(service.glob("budgets-*.jsonl"))
    for path in files:
        observed=[r for r in rows_from(path) if first<=r["start_us"]<=r["end_us"]<=last]
        active=[r for r in observed if r["active_decoders"]]
        if any(r["budget"]!=limit or r["decision"]!="fixed" or r["prefill_rows"]>limit for r in active):
            raise ValueError(f"incorrect active-decode budget: {path}")
        mixed=[r for r in active if r["prefill_rows"]>0]
        chunks=[(rid,prior,size,total) for r in mixed for rid,prior,size,total in r["prompt_progress"]]
        for r in mixed:
            if sum(n for rid,offset,n,total in r["prompt_progress"])!=r["prefill_rows"]:
                raise ValueError(f"logged prefill slices do not sum to the budgeted rows: {path}")
        yield dict(variant=tag,profile=suite,pid=int(path.stem.split("-")[-1]),budget=limit,
                   boundary="before and after probes" if bounds else "estimated measurement edges",
                   steps=len(observed),steps_with_decoders=len(active),steps_with_decoder_and_prefill=len(mixed),
                   steps_with_both_row_types=sum(r["decode_rows"]>0 and r["prefill_rows"]>0 for r in observed),
                   full_budget_steps=sum(r["prefill_rows"]==limit for r in mixed),
                   max_prefill_with_decoders=max((r["prefill_rows"] for r in mixed),default=None),
                   partial_first_slices=sum(prior==0 and size<total for rid,prior,size,total in chunks),
                   short_partial_first_slices=sum(prior==0 and size<total<=128 for rid,prior,size,total in chunks),
                   resumed_prefills=sum(prior>0 for rid,prior,size,total in chunks),
                   scheduler_p95_us=percentile([r["scheduler_us"] for r in observed]),
                   mixed_ingress_to_update_p95_us=percentile([r["end_us"]-r["start_us"] for r in mixed]),
                   source=str(path))


def describe(tag,suite,directory):
    score=json.loads((directory/"score.json").read_text())
    measured=index(load(directory/"per-request.jsonl"))
    routes=index(load(directory/"routes.jsonl"))
    tokens=index(load(directory/"tokens.jsonl"))
    assign={rid:routes.get(rid,{}).get("replica","unrouted") for rid in measured}
    by_replica=defaultdict(list)
    for rid,group in assign.items():
        by_replica[group].append(measured[rid])
    groups=[]
    for group,rows in sorted(by_replica.items()):
        changes=[]
        for r in rows:
            stamps=tokens.get(r["request_id"],{}).get("token_times_us",[])
            changes.extend(b-a for a,b in zip(stamps,stamps[1:]))
        def p95(key):
            return percentile([r[key] for r in rows if r.get(key) is not None])
        groups.append(dict(variant=tag,profile=suite,replica=group,planned=len(rows),
            success=sum(r["status"]=="success" for r in rows),passes=sum(r["passes"] for r in rows),
            ttft_p95_us=p95("ttft_us"),visible_request_p95_of_p95_us=p95("client_chunk_p95_us"),
            engine_request_p95_of_p95_us=p95("server_itl_p95_us"),observed_token_intervals=len(changes),
            intervals_over_100ms=sum(v>100000 for v in changes),pooled_engine_itl_p95_us=percentile(changes),
            source=str(directory)))
    return score,assign,groups


def pair(name,phase,out):
    b4=name=="B4"
    tags=("B4-static","B4-backlog") if b4 else ("S2-main1024","S2-main64")
    tests={"mixed":"-raw-01-mixed","burst":"-raw-01-burst","k64":"-raw-k64-pressure-01"}
    if not b4:
        tests.update({p:f"-raw-{p}-pressure-01" for p in ("k128","r7p5","k256")})
    if phase=="validation":
        tests={}
    if phase=="validation" or b4:
        tests["validation-mixed"]="-validation-01-validation-mixed"
    out.mkdir(exist_ok=True,parents=True)
    all_groups,all_switches,budgets,summary=[],[],[],[]
    for suite,suffix in tests.items():
        before,after=dirs=[Path("runs")/(tag+suffix)/"engine" for tag in tags]
        compare(before,after,None,out/suite)
        data=[describe(tag,suite,d) for tag,d in zip(tags,dirs)]
        for i,(score,assign,groups) in enumerate(data):
            all_groups.extend(groups)
            if not b4:
                cap=(1024,64)[i]
                service=Path("runs")/f"S2-ep6-cap{cap}-01-ep6"
                rows=list(budget_rows(tags[i],suite,score,service,cap))
                if len(rows)!=6:
                    raise ValueError(f"expected six main-group budget logs: {service}")
                budgets.extend(rows)
        (a,left,_),(b,right,_)=data
        counts=Counter((left[rid],right[rid]) for rid in left)
        switches=sum(count for (x,y),count in counts.items() if x!=y and "unrouted" not in (x,y))
        for rid in left:
            all_switches.append(dict(profile=suite,request_id=rid,parent=left[rid],candidate=right[rid],
                reassigned=left[rid]!=right[rid] if "unrouted" not in (left[rid],right[rid]) else None))
        both=all(x["send_valid"] and x.get("matched_engine") for x in (a,b))
        row=dict(profile=suite,planned=a["planned"],both_send_valid_and_matched=both,
                 observed_route_changes=switches,missing_route_either=sum("unrouted" in pair for pair in zip(left.values(),[right[k] for k in left])),
                 delta_passes=b["passes"]-a["passes"])
        for group,s in (("parent",a),("candidate",b)):
            for key in ("passes","success","p95_ttft_us","short_p95_ttft_us","long_p95_ttft_us",
                        "p95_of_request_chunk_p95_us","p95_of_request_itl_p95_us","output_tokens_s","drain_confirmed"):
                row[group+"_"+key]=s.get(key)
            row[group+"_coverage_k64"]=s.get("progress",{}).get("fraction_at_or_above",{}).get("64")
        summary.append(row)
    if b4 or phase=="validation":
        base,candidate=[Path("runs")/(tag+"-validation-01-validation-quality") for tag in tags]
        plan=Path("runs/validation-input-v1/qa-all.jsonl")
        cmd=[sys.executable,"eval/quality.py",plan,candidate/"client.jsonl","--nll",candidate/"nll.jsonl",
             "--base",base/"quality-rows.jsonl","--rows",out/"quality-paired-rows.jsonl"]
        save(out/"quality-paired.json",json.loads(subprocess.check_output(cmd)))
    table(out/"summary.csv",summary)
    table(out/"by-replica.csv",all_groups)
    table(out/"route-changes.csv",all_switches)
    table(out/"main-budget-steps.csv",budgets)
    print(json.dumps(dict(parent=tags[0],candidate=tags[1],profiles=len(tests),out=str(out))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name",choices=["B4","S2-ep6"])
    p.add_argument("phase",choices=["compare","validation"])
    p.add_argument("out",type=Path)
    args=p.parse_args()
    pair(args.name,args.phase,args.out)
