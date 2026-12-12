"""Verify unchanged, observed per-ID replica assignments in static-layout comparisons."""
import argparse
from collections import Counter
import json
from pathlib import Path
from score import index,load


def assignments(plan,base,candidate):
    expected=index(load(plan))
    before=index(load(base))
    after=index(load(candidate))
    left=set(before)
    right=set(after)
    if (left|right)-expected.keys():
        raise ValueError("route logs include another workload")
    mismatches=[{"request_id":rid,"base":before[rid]["replica"],"candidate":after[rid]["replica"]}
                for rid in sorted(left&right) if before[rid]["replica"]!=after[rid]["replica"]]
    return dict(planned=len(expected),observed_base=len(left),observed_candidate=len(right),
                missing_base=sorted(expected.keys()-left),missing_candidate=sorted(expected.keys()-right),
                base_counts=dict(Counter(r["replica"] for r in before.values())),
                candidate_counts=dict(Counter(r["replica"] for r in after.values())),changed=mismatches,
                identical=len(left)==len(right)==len(expected) and not mismatches)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("base",type=Path)
    p.add_argument("candidate",type=Path)
    a=p.parse_args()
    result=assignments(a.manifest,a.base,a.candidate)
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if result["identical"] else 1)
