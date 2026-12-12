"""Compare identical arrivals across layouts, optionally conditioning on the fixed target replica."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def read(directory, filename):
    with (directory/filename).open(encoding="utf8") as src:
        rows = [json.loads(line) for line in src]
    indexed = {r["request_id"]: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"ambiguous request IDs in {directory/filename}")
    return indexed


def quantile(values, fraction):
    return sorted(values)[math.ceil(len(values)*fraction)-1] if values else None


def compare(parent, variant, replica, out):
    if not replica:
        hashes=[json.loads((d/"score.json").read_text())["manifest_sha256"] for d in (parent,variant)]
        if hashes[0]!=hashes[1]:
            raise ValueError("complete replay manifests differ")
    left = read(parent,"per-request.jsonl")
    right = read(variant,"per-request.jsonl")
    if replica:
        routes = read(variant,"routes.jsonl")
        if not right.keys() <= routes.keys():
            raise ValueError("a scheduled request has unknown assignment")
        right = {rid:r for rid,r in right.items() if routes[rid]["replica"]==replica}
    if not right or not right.keys() <= left.keys() or (not replica and set(right)!=set(left)):
        raise ValueError("selected plans do not match")
    shifts = {r["planned_us"]-left[rid]["planned_us"] for rid,r in right.items()}
    if len(shifts)!=1 or any(r["input_tokens"]!=left[rid]["input_tokens"] for rid,r in right.items()):
        raise ValueError("arrival spacing or input length changed")
    metrics = ["ttft_us","client_chunk_p95_us","server_tpot_us","server_itl_p95_us"]
    details = []
    for rid,r in right.items():
        l = left[rid]
        row = dict(request_id=rid, input_tokens=l["input_tokens"], parent_status=l["status"],
                   variant_status=r["status"], parent_pass=l["passes"], variant_pass=r["passes"])
        for m in metrics:
            row[f"parent_{m}"] = l[m]
            row[f"variant_{m}"] = r[m]
            matched = l["status"]==r["status"]=="success" and l[m] is not None and r[m] is not None
            row[f"paired_delta_{m}"] = r[m]-l[m] if matched else None
        details.append(row)
    out.mkdir(parents=True, exist_ok=True)
    with (out/"requests.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(details[0]))
        w.writeheader()
        w.writerows(details)
    summary = dict(parent=str(parent), variant=str(variant), replica=replica, planned=len(details),
                   parent_pass=sum(r["parent_pass"] for r in details), variant_pass=sum(r["variant_pass"] for r in details))
    summary["latencies_on_successful_pairs"] = {}
    for m in metrics:
        rows = [r for r in details if r[f"paired_delta_{m}"] is not None]
        summary["latencies_on_successful_pairs"][m] = dict(n=len(rows),
            parent_p95=quantile([r[f"parent_{m}"] for r in rows],.95),
            variant_p95=quantile([r[f"variant_{m}"] for r in rows],.95),
            median_within_id_delta=statistics.median(r[f"paired_delta_{m}"] for r in rows) if rows else None)
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n", encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent",type=Path)
    p.add_argument("variant",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--replica",help="main or aux, based on the variant's static route log")
    a=p.parse_args()
    compare(a.parent,a.variant,a.replica,a.out)
