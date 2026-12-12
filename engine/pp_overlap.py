"""Check PP stage schedules and measure simultaneous CUDA work in a multi-request trace."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re

from replica_timeline import intersect, kernel_type, merge, read_kineto, union_ns
import matplotlib.pyplot as plt


def load_rows(path):
    return list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))


def find_one(root, pattern):
    found = list(root.glob(pattern))
    if len(found) != 1:
        raise ValueError(f"{pattern} matched {len(found)} files in {root}")
    return found[0]


def execution_scopes(path, stage, records):
    with gzip.open(path,"rt",encoding="utf-8") as fp:
        trace=json.load(fp)
    gpu={x["args"]["External id"]: x for x in trace["traceEvents"]
         if x.get("cat")=="gpu_user_annotation" and x["name"].startswith("execute_context")}
    ordered=sorted((x for x in trace["traceEvents"] if x.get("cat")=="user_annotation"),
                   key=lambda x:x["ts"])
    mark="pp.send/native/" if stage==0 else "pp.recv/native/"
    marks=[x for x in ordered if x["name"].startswith(mark)]
    by_step={r["stage_step"]:r for r in records}
    scopes={}
    for cpu in ordered:
        extent=gpu.get(cpu["args"].get("External id"))
        if extent is None:
            continue
        boundaries=[x for x in marks if x["tid"]==cpu["tid"] and
                    (x["ts"]>=cpu["ts"] if stage==0 else x["ts"]<=cpu["ts"])]
        if not boundaries:
            continue
        selected=boundaries[0 if stage==0 else -1]
        step=int(selected["name"].split("/")[-1])
        row=by_step[step]
        desc=re.fullmatch(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)",cpu["name"])
        if not desc or [int(desc[2]),int(desc[4])]!=[row["prefill_rows"],row["decode_rows"]]:
            raise ValueError(f"operator shape and stage metadata disagree at stage {stage}, step {step}")
        lo=trace["baseTimeNanoseconds"]+round(extent["ts"]*1000)
        hi=lo+round(extent["dur"]*1000)
        if step in scopes:
            raise ValueError("duplicate model scope for a stage step")
        scopes[step]=(row,lo,hi)
    return scopes


def main(run, client, out):
    out.mkdir(exist_ok=False, parents=True)
    clients = load_rows(client/"client.jsonl")
    ids={r["request_id"] for r in clients}
    if len(ids)!=len(clients) or any(r["status"]!="success" for r in clients):
        raise ValueError("expected distinct completed client requests")
    rows_dir=run/"pp-stage-events"
    stages = []
    for stage in (0,1):
        records=load_rows(find_one(rows_dir,f"forward-{stage}-*.jsonl"))
        stages.append([row for row in records if any(any(rid.startswith("chatcmpl-"+i+"-") for i in ids)
                                                    for rid,_,_ in row["schedule"])])
    if not stages[0] or [r["batch_id"] for r in stages[0]] != [r["batch_id"] for r in stages[1]]:
        raise ValueError("stage batch IDs missing or differ in scheduler order")
    internal_to_external = {}
    prior = {}
    violations = []
    for a,b in zip(*stages):
        if a["schedule"]!=b["schedule"]:
            raise ValueError("stage schedules differ")
        for rid,start,length in a["schedule"]:
            matched=[i for i in ids if rid.startswith("chatcmpl-"+i+"-")]
            if len(matched)!=1:
                raise ValueError(f"unrecognized request in diagnostic window: {rid}")
            internal_to_external[rid]=matched[0]
            expected=prior.get(rid,0)
            if start!=expected:
                violations.append([rid,start,expected])
            prior[rid]=start+length
    if set(internal_to_external.values())!=ids:
        raise ValueError("not every client request appeared at both PP stages")
    paths=[find_one(run/"trace",f"{client.name}_dp0_pp{s}_*.gz") for s in (0,1)]
    kernels=read_kineto(paths,out)
    ranks=defaultdict(list)
    for start,end,index,device,stream,name in kernels:
        if index!=device:
            raise ValueError("expected logical CUDA devices 0 and 1")
        ranks[index].append((start,end,kernel_type(name)))
    left=max(min(a for a,_,_ in ranks[s]) for s in (0,1))
    right=min(max(b for _,b,_ in ranks[s]) for s in (0,1))
    if right<=left:
        raise ValueError("the two ranks have no common device time")
    flags={"model":lambda k:k in ("attention","MoE / matmul"),
           "non_transport":lambda k:k!="collective / transport",
           "transport":lambda k:k=="collective / transport"}
    overlap={}
    windows={}
    for label,match in flags.items():
        pair=[merge([(max(a,left),min(b,right)) for a,b,k in ranks[s]
                     if b>left and a<right and match(k)]) for s in (0,1)]
        both=intersect(*pair)
        overlap[label]=dict(stage0_ms=union_ns(pair[0])/1e6,stage1_ms=union_ns(pair[1])/1e6,
                            both_stages_ms=union_ns(both)/1e6,segments=len(both))
        windows[label]=pair
    scopes=[{step:(row,intersect(windows["model"][s],[(lo,hi)])) for step,(row,lo,hi)
             in execution_scopes(paths[s],s,stages[s]).items()} for s in (0,1)]
    pairs=[]
    for step0,(r0,iv0) in scopes[0].items():
        for step1,(r1,iv1) in scopes[1].items():
            both=intersect(iv0,iv1)
            if both:
                requests0={rid for rid,_,_ in r0["schedule"]}
                requests1={rid for rid,_,_ in r1["schedule"]}
                pairs.append({"stage0_step":step0,"stage1_step":step1,
                              "stage0_batch":r0["batch_id"],"stage1_batch":r1["batch_id"],
                              "shared_request_count":len(requests0 & requests1),
                              "model_overlap_ms":union_ns(both)/1e6})
    if not pairs:
        raise ValueError("no model kernels can be assigned to overlapping PP batches")
    with (out/"concurrent-batches.csv").open("x",newline="",encoding="utf-8") as fp:
        writer=csv.DictWriter(fp,fieldnames=pairs[0].keys())
        writer.writeheader(); writer.writerows(pairs)
    with (out/"paired-batches.csv").open("x",newline="",encoding="utf-8") as fp:
        w=csv.writer(fp)
        w.writerow(["batch","requests","prefill","decode","physical_rows","graph","stage0_ms","stage1_ms","request_offsets"])
        for a,b in zip(*stages):
            w.writerow([a["batch_id"],a["requests"],a["prefill_rows"],a["decode_rows"],a["physical_rows"],a["graph_mode"],
                        a["forward_ms"],b["forward_ms"],json.dumps(a["schedule"],separators=(",",":"))])
    fig,ax=plt.subplots(figsize=(12,3.2))
    for s in (0,1):
        for i,(name,color) in enumerate([("model","#2563ad"),("transport","#cb483e")]):
            ax.broken_barh([((a-left)/1e6,(b-a)/1e6) for a,b in windows[name][s]],
                           (s-.30+i*.30,.29),facecolors=color,label=name if s==0 else None)
    ax.invert_yaxis()
    ax.set(yticks=[0,1],yticklabels=[f"PP stage {s} / GPU {stages[s][0]['physical_index']}" for s in (0,1)],
           xlim=(0,(right-left)/1e6),xlabel="Time in common capture window (ms)",title="Native PP2 under 12 independent streams")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.26),frameon=False,ncol=2)
    fig.tight_layout(); fig.savefig(out/"timeline.png",dpi=165); plt.close(fig)
    requests_in_flight=0
    max_in_flight=0
    for t,change in sorted([(r["send_us"],1) for r in clients]+[(r["end_us"],-1) for r in clients]):
        requests_in_flight+=change
        max_in_flight=max(requests_in_flight,max_in_flight)
    result=dict(client=client.name,service=run.name,responses=len(clients),client_max_inflight=max_in_flight,
                all_e2e_paired_model_steps=len(stages[0]),
                full_request_batch_size_histogram=Counter(r["requests"] for r in stages[0]),
                request_offset_gaps=violations,common_kernel_window_ns=[left,right],duration_ms=(right-left)/1e6,
                kernel_counts_by_stage=[len(ranks[s]) for s in (0,1)],overlap=overlap,
                gpu_model_scopes_joined=[len(s) for s in scopes],
                concurrent_stage_batch_pairs=len(pairs),
                pairs_with_shared_requests=sum(p["shared_request_count"]>0 for p in pairs),
                model_overlap_assigned_to_batch_pair_ms=sum(p["model_overlap_ms"] for p in pairs),
                traces=[{"physical":stages[s][0]["physical_index"],"uuid":stages[s][0]["uuid"],
                         "sha256":hashlib.sha256(path.read_bytes()).hexdigest()} for s,path in enumerate(paths)])
    (out/"overlap.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("service",type=Path)
    p.add_argument("client",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    main(args.service,args.client,args.out)
