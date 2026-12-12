"""Align one EP6+PP2 or EP6+EP2 Kineto window and measure per-group GPU kernel overlaps."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from timeline import kernel_type, read_kineto, union_ns
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def merge(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end,result[-1][1]))
        else:
            result.append((start,end))
    return result


def intersect(a, b):
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        start, end = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if end > start:
            out.append((start,end))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def source_rows(main, auxiliary, prefix):
    lanes = []
    for root, size in [(main,6),(auxiliary,2)]:
        env = dict(l.split("=",1) for l in (root/"launch.env").read_text().splitlines() if "=" in l)
        group=env["layout"].upper()
        if (size==6 and group!="EP6") or (size==2 and group not in ("PP2","EP2")):
            raise ValueError(f"unexpected {size}-card group {group}")
        cards = list(map(int,env["physical_cards"].split(",")))
        uuids = env["CUDA_VISIBLE_DEVICES"].split(",")
        paths = sorted((root/"trace").glob(f"{prefix}_*.pt.trace.json.gz"))
        if len(paths) != size or len(cards) != size or len(uuids) != size:
            raise ValueError(f"{root}: expected {size} physical ranks and source files")
        for path in paths:
            matches = re.search(r"_dp(\d+)_pp(\d+)_",path.name)
            rank = int(matches[2 if group=="PP2" else 1])
            lanes.append(dict(trace_index=len(lanes),group=group,rank=rank,physical=cards[rank],
                              pp_mode=(env.get("MOE_PP_MODE") or "native") if group=="PP2" else "",
                              uuid=uuids[rank],source=path.as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    if len({lane["uuid"] for lane in lanes}) != 8:
        raise ValueError("expected eight distinct physical GPUs")
    return lanes


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    lanes = source_rows(args.main, args.aux, args.prefix)
    raw = read_kineto([Path(row["source"]) for row in lanes],args.out)
    groups = defaultdict(list)
    for start,end,idx,device,stream,name in raw:
        if device != lanes[idx]["rank"]:
            raise ValueError(f"logical device disagrees with recorded UUID order for {idx}")
        groups[idx].append((start,end,kernel_type(name)))
    if len(groups)!=8:
        raise ValueError("one or more ranks captured no GPU kernels")
    left=max(min(s for s,_,_ in items) for items in groups.values())
    right=min(max(e for _,e,_ in items) for items in groups.values())
    if left>=right:
        raise ValueError("empty all-rank common kernel interval")
    colors={"model":"#2563ad","transport":"#cb483e"}
    if any(k=="boundary codec" for events in groups.values() for _,_,k in events):
        colors["codec"]="#8453a1"
    colors["other"]="#a2b7ab"
    lane_intervals={}
    totals=[]
    fig,ax=plt.subplots(figsize=(12,5))
    for lane in lanes:
        idx=lane["trace_index"]
        buckets=defaultdict(list)
        for s,e,k in groups[idx]:
            if e<=left or s>=right:
                continue
            label=("transport" if k=="collective / transport" else
                   "model" if k in ("attention","MoE / matmul") else
                   "codec" if k=="boundary codec" else "other")
            buckets[label].append((max(left,s),min(right,e)))
        lane_intervals[idx]={k:merge(buckets[k]) for k in colors}
        lane["all_trace_kernels"]=len(groups[idx])
        totals.append(dict(trace_index=idx,physical=lane["physical"],
                           **{k+"_ms":union_ns(lane_intervals[idx][k])/1e6 for k in colors}))
        for offset,(k,color) in enumerate(colors.items()):
            bars=[((s-left)/1e6,(e-s)/1e6) for s,e in lane_intervals[idx][k]]
            band=.72/len(colors)
            ax.broken_barh(bars,(idx-.36+band*offset,band),facecolors=color)
    ax.set_yticks(range(8),labels=[f"{r['group']} rank {r['rank']} / GPU {r['physical']}" for r in lanes])
    ax.invert_yaxis()
    pp=lanes[-1]["group"]=="PP2"
    auxiliary=f"PP2 ({lanes[-1]['pp_mode']})" if pp else "EP2"
    ax.set(xlim=(0,(right-left)/1e6),xlabel="Time in common eight-GPU window (ms)",
           title=args.title or f"Concurrent diagnostic requests at EP6 and {auxiliary}")
    ax.grid(axis="x",alpha=.18)
    labels={"model":"MoE / matrix multiply / attention","transport":"NCCL / transport kernel",
            "codec":"Boundary codec","other":"Other kernel"}
    ax.legend(handles=[Patch(color=color,label=labels[k]) for k,color in colors.items()],
              loc="upper center",bbox_to_anchor=(.5,-.17),ncol=len(colors),frameon=False)
    fig.tight_layout()
    fig.savefig(args.out/"timeline.png",dpi=170,bbox_inches="tight")
    plt.close(fig)
    def intervals(name,k):
        ids={"ep":range(6),"pp":range(6,8),"aux_ep":range(6,8),
             "stage0":[6],"stage1":[7],"aux_rank0":[6],"aux_rank1":[7]}[name]
        return merge([p for idx in ids for p in lane_intervals[idx][k]])
    overlap={}
    aux="pp" if pp else "aux_ep"
    r0,r1=("stage0","stage1") if pp else ("aux_rank0","aux_rank1")
    for a,b in [(("ep","transport"),(aux,"transport")),(("ep","model"),(aux,"model")),
                (("ep","transport"),(aux,"model")),(("ep","model"),(aux,"transport")),
                ((r0,"model"),(r1,"model")),((r0,"transport"),(r1,"transport"))]:
        series=intersect(intervals(*a),intervals(*b))
        key=f"{a[0]}_{a[1]}_and_{b[0]}_{b[1]}"
        overlap[key]={"union_ms":union_ns(series)/1e6,"segments":len(series)}
    for name,rows in (("physical-ranks",lanes),("common-activity",totals)):
        with (args.out/(name+".csv")).open("x",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    out=dict(start_ns=left,end_ns=right,duration_ms=(right-left)/1e6,overlap=overlap,
             auxiliary_layout=lanes[-1]["group"],pp_mode=lanes[-1]["pp_mode"],
             model_kernel_definition="attention, MoE, or matrix-multiply symbol under analysis/timeline.py",
             interval_definition="intersection of first-to-last GPU kernel spans of all eight traces")
    (args.out/"overlap.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("main",type=Path)
    p.add_argument("aux",type=Path)
    p.add_argument("prefix")
    p.add_argument("out",type=Path)
    p.add_argument("--title",help="override the title derived from the auxiliary launch environment")
    main(p.parse_args())
