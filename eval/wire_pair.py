"""Compare two completed fixed-router PP variants on identical performance and QA inputs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from route_match import assignments
from token_equivalence import compare as compare_tokens
from score import index,load,percentile,rows_from

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"analysis"))
from matched_layout import compare as compare_latency


def replica_metrics(directory):
    routes=index(load(directory/"routes.jsonl"))
    first_commit={r["request_id"]:r["token_times_us"][0] for r in rows_from(directory/"tokens.jsonl") if r["token_times_us"]}
    groups={}
    for r in rows_from(directory/"per-request.jsonl"):
        rid=r["request_id"]
        route=routes.get(rid,{})
        values=dict(wsl_ttft_us=r["ttft_us"],wsl_within_request_p95_gap_us=r["client_chunk_p95_us"],
                    engine_within_request_p95_itl_us=r["server_itl_p95_us"],engine_tpot_us=r["server_tpot_us"],
                    gateway_to_engine_first_us=first_commit[rid]-route["server_us"] if rid in first_commit and route else None)
        group=groups.setdefault(route.get("replica","unrouted"),dict(requests=0,passes=0,metrics={}))
        group["requests"]+=1
        group["passes"]+=r["passes"]
        for k,value in values.items():
            observed=group["metrics"].setdefault(k,[])
            if value is not None:
                observed.append(value)
    for group in groups.values():
        group["metrics"]={k:dict(observed=len(values),p95=percentile(values)) for k,values in group["metrics"].items()}
    return groups


def pair(a):
    runs=Path("runs")
    out=runs/f"wire-{a.child}-vs-{a.parent}"
    out.mkdir(exist_ok=True)
    results={}
    for name,manifest,suffix in [("mixed",runs/"client-input-v1/dev-mixed-r2.jsonl","-raw-01-mixed"),
                                 ("decode",runs/"dev-pressure-v1/k64/manifest.jsonl","-raw-k64-pressure-01")]:
        parent=runs/(a.parent+suffix)/"engine"
        child=runs/(a.child+suffix)/"engine"
        routes=assignments(manifest,parent/"routes.jsonl",child/"routes.jsonl")
        (out/(name+"-routing.json")).write_text(json.dumps(routes,indent=2)+"\n")
        comparison=compare_tokens(manifest,parent/"tokens.jsonl",child/"tokens.jsonl",
                                  child/"routes.jsonl" if routes["identical"] else None)
        (out/(name+"-tokens.json")).write_text(json.dumps(comparison,indent=2)+"\n")
        groups=[None,"main","aux"] if routes["identical"] else [None]
        for tag in groups:
            compare_latency(parent,child,tag,out/(name+"-"+(tag or "whole")))
        results[name]=dict(roles_identical=routes["identical"],matching_sequences=comparison["identical"],
                           compared=comparison["compared"],by_replica=comparison["by_replica"],
                           measured_parent=replica_metrics(parent),measured_candidate=replica_metrics(child))
    for name,manifest in [("quality-aux",runs/"client-input-v1/dev-qa-aux.jsonl"),
                          ("quality-aux-long",runs/"client-input-v1/dev-qa-aux-long-reference.jsonl")]:
        parent=runs/(a.parent+"-raw-01-"+name)
        child=runs/(a.child+"-raw-01-"+name)
        for run in (parent,child):
            routing=json.loads((run/"aux-routes.json").read_text())
            if not routing["matched"] or routing["expected_name"]!="aux":
                raise ValueError(f"incomplete QA routing evidence: {run}")
        prefix="quality-paired" if a.primary else "quality-vs-"+a.parent
        cmd=[sys.executable,ROOT/"eval/quality.py",manifest,child/"client.jsonl","--nll",child/"nll.jsonl",
             "--base",parent/"quality-rows.jsonl","--rows",child/(prefix+"-rows.jsonl")]
        with (child/(prefix+".json")).open("w") as f:
            subprocess.run(cmd,check=True,stdout=f)
        q=json.loads((child/(prefix+".json")).read_text())
        counts=[r["completion_tokens"] for r in load(child/(prefix+"-rows.jsonl")) if r["completion_tokens"] is not None]
        results[name]={k:q[k] for k in ("documents","complete_paired_questions","delta_f1_points","delta_nll_nat_per_token",
                                        "within_point_tolerances","paired_delta_95pct_document_bootstrap","generation_termination")}
        results[name]["observed_output_tokens_range"]=[min(counts),max(counts)] if counts else None
    (out/"summary.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent",help="fixed-router parent name, e.g. S1-static or C0-fixed")
    p.add_argument("child",help="fixed-router candidate name, e.g. C1-fixed")
    p.add_argument("--primary",action="store_true",help="mark this as the candidate's primary QA comparison")
    pair(p.parse_args())
