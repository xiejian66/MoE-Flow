"""Audit actual natural-generation and teacher-forced routing in a whole-system QA run."""
import argparse
import json
from collections import Counter
from pathlib import Path
from score import index, load, rows_from


def audit(plan, run, gateway):
    inputs=index(load(plan))
    scores=index(load(run/"quality-rows.jsonl"))
    lo=json.loads((run/"clock-before.json").read_text())["probes"][-1]["server_us"]
    hi=json.loads((run/"clock-quality-end.json").read_text())["probes"][0]["server_us"]
    observed=index([r for r in rows_from(gateway) if r["event"]=="route" and lo<=r["server_us"]<=hi])
    expected=set(inputs)|{rid+"-nll" for rid in inputs}
    if set(observed)-expected:
        raise ValueError("another workload overlaps the quality window")
    rows=[]
    for rid,p in inputs.items():
        q=scores[rid]
        rows.append(dict(request_id=rid,sample_id=p["sample_id"],doc_id=p["doc_id"],
             generation_replica=observed.get(rid,{}).get("replica"),nll_replica=observed.get(rid+"-nll",{}).get("replica"),
             f1=q["f1"],n_ref=q["n_ref"],nll_sum=q["nll_sum"],generation_status=q["status"]))
    return dict(expected=len(expected),observed=len(observed),missing=sorted(expected-observed.keys()),
                generation_counts=dict(Counter(r["generation_replica"] for r in rows)),
                nll_counts=dict(Counter(r["nll_replica"] for r in rows)),rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","run","gateway","out"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    a.out.write_text(json.dumps(audit(a.plan,a.run,a.gateway),ensure_ascii=False,indent=2)+"\n")
