"""Recalculate the full-host HW0 switch controls and check SM89 bitmap results."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
from statistics import median


def isolation(path):
    source=path.read_text(encoding="utf-8",errors="replace")
    records=[json.loads(s) for s in re.findall(r'ISOLATION\s+(\{[^{}]+\})',source)]
    groups={"ep8":[list(range(8))],"ep7_without_gpu2":[[0,1,3,4,5,6,7]],
            "ep7_without_gpu1":[[0,2,3,4,5,6,7]],"ep6_plus_ep2":[[0,3,4,5,6,7],[1,2]]}
    expected={(total,name,tuple(members)) for total in (56,224,1792)
              for name,sets in groups.items() for members in sets}
    if len(records)!=len(expected) or {(r["all_tokens"],r["layout"],tuple(r["members"])) for r in records}!=expected:
        raise ValueError("missing or repeated total, layout, subgroup")
    totals=Counter()
    for r in records:
        if len(r["samples_ms"])!=8 or round(median(r["samples_ms"]),5)!=r["median_ms"]:
            raise ValueError("invalid sample count or reported median")
        totals[r["layout"],r["all_tokens"]]+=len(r["members"])*r["rows_per_rank"]
    if any(total!=n for (_,n),total in totals.items()):
        raise ValueError("whole-host token count changed between treatments")
    selected={r["layout"]:r for r in records if r["all_tokens"]==224 and r["layout"]!="ep6_plus_ep2"}
    a=selected["ep7_without_gpu1"]["samples_ms"]
    b=selected["ep7_without_gpu2"]["samples_ms"]
    deltas=[x-y for x,y in zip(a,b)]
    return dict(medians_ms={k:r["median_ms"] for k,r in selected.items()},
                remove_gpu1_minus_remove_gpu2_ms=deltas,
                median_paired_delta_ms=median(deltas),records=records)


def host(run):
    data=list(map(json.loads,(run/"pinned-and-p2p.jsonl").read_bytes().splitlines()))
    peer=data.pop()
    matrix=peer["peer_access"]
    if set(matrix)!={f"{i}->{j}" for i in range(8) for j in range(8) if i!=j}:
        raise ValueError("incomplete CUDA peer matrix")
    with (run/"physical.csv").open() as fp:
        rows=list(csv.reader(fp,skipinitialspace=True))[1:]
    if [r[1] for r in rows]!=peer["physical_order"] or any(int(r[3].split()[0])>30 for r in rows):
        raise ValueError("physical list or initial idle threshold failed")
    if len(data)!=16 or {(r["index"],r["direction"]) for r in data}!={(i,d) for i in range(8) for d in ("H2D","D2H")}:
        raise ValueError("expected both directions on each physical GPU")
    for r in data:
        if (r["uuid"]!=rows[r["index"]][1] or not r["pinned"] or not r["link_query_completed_while_copy_pending"]
            or r["iterations"]!=80 or r["warmup"]!=12 or r["copy_bytes"]!=32*1024*1024 or
            abs(r["copy_bytes"]*r["iterations"]/(r["elapsed_ms"]*1e6)-r["decimal_GB_s"])>1.e-6):
            raise ValueError(f"invalid transfer or inactive link sample: {r}")
    pair=[r for r in data if r["direction"]=="H2D" and r["index"] in (1,2)]
    if pair[0]["numa"]!=pair[1]["numa"] or pair[0]["cpus"]!=pair[1]["cpus"]:
        raise ValueError("GPU1/GPU2 NUMA control mismatch")
    transports=Counter()
    examples={}
    for path in sorted(run.glob("nccl-*.log")):
        for n,line in enumerate(path.read_text(errors="replace").splitlines(),1):
            hit=re.search(r"\bvia\s+(\S+)",line)
            if hit and "Channel" in line:
                key=hit[1]
                transports[key]+=1
                examples.setdefault(key,dict(file=path.name,line=n,text=line))
    if not transports:
        raise ValueError("no explicit channel transport evidence")
    return dict(peer_enabled=sum(matrix.values()),directions=len(matrix),copies=data,
                transport_log_counts=transports,transport_examples=examples)


def bitmap(run):
    direct=list(map(json.loads,(run/"check.jsonl").read_bytes().splitlines()))
    device=direct.pop()
    cross=list(map(json.loads,(run/"cross.jsonl").read_bytes().splitlines()))
    modes=("C0","C1","C2","C3")
    if (device["sm"]!=[8,9] or len(direct)!=20 or
            {(r["mode"],r["probe"]) for r in direct}!={(m,i) for m in modes for i in range(5)} or
            any(not r["bitwise_reference"] or r["graph_replay"]!=bool(r["rows"]) for r in direct)):
        raise ValueError("incomplete bitmap reference or graph-replay checks")
    shapes=(31,32,33,129,4095,4096,4097,8200)
    if (len(cross)!=32 or {(r["mode"],r["rows"]) for r in cross}!={(m,n) for m in modes for n in shapes}
            or any(not r["exact_vs_legacy"] for r in cross)):
        raise ValueError("incomplete cross-codec checks")
    return dict(device=device,reference=len(direct),graph_replay=sum(r["graph_replay"] for r in direct),
                cross_codec=len(cross),rows=shapes)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    if (a.run/"exit").read_text().strip()!="0":
        raise ValueError("unsuccessful HW0 command")
    result=dict(service=a.run.name,host=host(a.run),isolation=isolation(a.run/"isolation.log"),
                bitmap=bitmap(a.run),scope="Single-GPU pinned copy and synthetic BF16 gather/reduce-scatter. "
                    "NCCL channel logs describe these microbenchmarks. Transport counts are log lines.")
    with a.out.open("x") as fp:
        json.dump(result,fp,indent=2)
        fp.write("\n")
