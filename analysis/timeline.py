"""Summarize per-process CUDA kernel intervals from an Nsight Systems SQLite export."""
import argparse
import csv
from collections import defaultdict
import gzip
from itertools import groupby
import json
from pathlib import Path
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def kernel_type(name):
    for kind, keys in [("collective / transport", ("nccl", "allreduce", "all_gather", "alltoall")),
                       ("boundary codec", ("pack_kernel","unpack_kernel","fused_pack","split_pack","split_quant")),
                       ("KV update", ("reshape_and_cache", "write_kv_cache")),
                       ("attention", ("attention","flash_fwd","flash::","paged_attn","flashattn")),
                       ("MoE / matmul", ("moe","gemm","gemv","marlin","cutlass","grouped_mm","matmul"))]:
        if any(k in name.lower() for k in keys):
            return kind
    return "other kernel"


def union_ns(intervals):
    total = 0
    last = -1
    for a,b in sorted(intervals):
        total += max(0, b - max(last, a))
        last = max(last,b)
    return total


def read_nsys(db):
    with sqlite3.connect(db.as_uri()+"?mode=ro", uri=True) as conn:
        query = """SELECT k.start, k.end, k.globalPid, k.deviceId, k.streamId, s.value
                   FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
                   ORDER BY k.start"""
        return list(conn.execute(query))


def read_kineto(paths, out):
    events = []
    hosts = set()
    mapping = []
    for i, path in enumerate(paths):
        opener = gzip.open if path.suffix==".gz" else open
        with opener(path,"rt",encoding="utf8") as f:
            trace = json.load(f)
        hosts.add(trace["host_name"])
        base = trace["baseTimeNanoseconds"]
        for item in trace["traceEvents"]:
            if item.get("ph")!="X" or item.get("cat")!="kernel":
                continue
            info=item.get("args",{})
            start=base+round(item["ts"]*1000)
            events.append((start,start+round(item["dur"]*1000),i,
                           info.get("device",item["pid"]),info.get("stream",item["tid"]),item["name"]))
        mapping.append(dict(trace_index=i,source=str(path),rank=trace.get("distributedInfo",{}).get("rank"),
                            host=trace["host_name"],base_ns=base))
    if len(hosts)!=1:
        raise ValueError("multi-rank timeline requires a single host")
    (out/"clock-and-rank.json").write_text(json.dumps(mapping,indent=2))
    return sorted(events)


def summarize(events, out, label):
    if not events:
        raise ValueError("no GPU kernels captured")
    lanes = defaultdict(list)
    collectives = defaultdict(list)
    with (out/"kernels.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["start_ns","end_ns",label,"device_id","stream_id","type","name"])
        for a,b,pid,dev,stream,name in events:
            kind = kernel_type(name)
            w.writerow([a,b,pid,dev,stream,kind,name])
            lanes[(pid,dev)].append((a,b,kind))
            if kind=="collective / transport":
                collectives[(pid,dev,name)].append(b-a)
    with (out/"collectives.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow([label,"device_id","symbol","launches","median_us","nearest_rank_p95_us"])
        for (pid,dev,name),durations in sorted(collectives.items()):
            ordered=sorted(durations)
            n=len(ordered)
            w.writerow([pid,dev,name,n,(ordered[(n-1)//2]+ordered[n//2])/2000,
                        ordered[(95*n+99)//100-1]/1000])
    with (out/"activity.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow([label,"device_id","kind","kernel_launches","union_active_ms","sum_duration_ms"])
        for lane,evts in sorted(lanes.items()):
            for kind,it in groupby(sorted(evts,key=lambda r:r[2]), lambda r:r[2]):
                series = [(a,b) for a,b,_ in it]
                w.writerow([*lane,kind,len(series),union_ns(series)/1e6,sum(b-a for a,b in series)/1e6])
    # For cross-rank comparisons, truncate all ranks to the same observed interval.
    # A transport kernel can wait on other ranks. Duration alone is not wire time.
    common_start = max(min(a for a,_,_ in events) for events in lanes.values())
    common_end = min(max(b for _,b,_ in events) for events in lanes.values())
    with (out/"common-interval.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow([label,"device_id","start_ns","end_ns","union_kernel_ms",
                    "transport_only_ms","transport_with_other_kernel_ms","no_kernel_ms"])
        if common_start < common_end:
            for lane, evts in sorted(lanes.items()):
                clipped = [(max(a,common_start),min(b,common_end),kind) for a,b,kind in evts
                           if b>common_start and a<common_end]
                all_ns = union_ns([(a,b) for a,b,_ in clipped])
                trans = union_ns([(a,b) for a,b,k in clipped if k=="collective / transport"])
                other = union_ns([(a,b) for a,b,k in clipped if k!="collective / transport"])
                w.writerow([*lane, common_start, common_end, all_ns/1e6,
                            (all_ns-other)/1e6, (other+trans-all_ns)/1e6,
                            (common_end-common_start-all_ns)/1e6])
    first = events[0][0]
    extent = min(100_000_000, max(e[1] for e in events)-first)
    colors = {"collective / transport":"#de7a49","boundary codec":"#8b5db5",
              "MoE / matmul":"#28767f","attention":"#4a84c4","KV update":"#b89e44","other kernel":"#b2bdc6"}
    fig, ax = plt.subplots(figsize=(11,max(3,.55*len(lanes)+1.6)),layout="constrained")
    labels = []
    for i,(lane,evts) in enumerate(sorted(lanes.items())):
        labels.append(f"{lane[0]} / dev {lane[1]}")
        bars = defaultdict(list)
        for a,b,kind in evts:
            if a>=first+extent:
                break
            bars[kind].append(((a-first)/1e6,(min(b,first+extent)-a)/1e6))
        for kind, intervals in bars.items():
            ax.broken_barh(intervals,(i-.32,.64),facecolors=colors[kind])
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set(xlim=(0,extent/1e6), xlabel="Milliseconds from first captured kernel",
           ylabel=label+" / CUDA device", title="GPU activity in the first captured interval")
    ax.legend(handles=[Patch(color=v,label=k) for k,v in colors.items()],
              loc="upper center",bbox_to_anchor=(.5,-.2),ncol=3,frameon=False)
    fig.savefig(out/"timeline.png",dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path,help="Nsight SQLite export or first rank-local Kineto trace")
    p.add_argument("out",type=Path)
    p.add_argument("--kineto",action="store_true",help="interpret source as Kineto JSON")
    p.add_argument("--other-ranks",type=Path,nargs="*",default=[])
    a=p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    events=(read_kineto([a.source,*a.other_ranks],a.out) if a.kineto else read_nsys(a.source.resolve()))
    summarize(events,a.out,"trace index" if a.kineto else "global pid")
