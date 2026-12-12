"""Compare committed model token IDs across two executions of one frozen manifest."""
import argparse
import json
from pathlib import Path
from score import index, load


def compare(plan, base, candidate, routes=None):
    ids=index(load(plan))
    before=index(load(base))
    after=index(load(candidate))
    if not (before.keys()|after.keys())<=ids.keys():
        raise ValueError("engine logs contain IDs outside the declared manifest")
    diffs=[]
    compared=0
    targets=index(load(routes)) if routes else {}
    groups={}
    if routes and set(targets)!=set(ids):
        raise ValueError("replica grouping requires a complete matched routing record")
    for rid,request in ids.items():
        if rid not in before or rid not in after:
            continue
        left,right=before[rid],after[rid]
        if (left["prompt_tokens"]!=request["input_tokens"] or right["prompt_tokens"]!=request["input_tokens"]):
            raise ValueError(f"prompt length mismatch for {rid}")
        x,y=left["token_ids"],right["token_ids"]
        compared+=1
        if routes:
            group=groups.setdefault(targets[rid]["replica"],dict(compared=0,identical=0))
            group["compared"]+=1
            group["identical"]+=x==y and left["finish_reason"]==right["finish_reason"]
        if x!=y or left["finish_reason"]!=right["finish_reason"]:
            first=next((i for i,(a,b) in enumerate(zip(x,y)) if a!=b),min(len(x),len(y)))
            diffs.append(dict(request_id=rid,first_token_difference=first if x!=y else None,
                              base_length=len(x),candidate_length=len(y),base_finish=left["finish_reason"],
                              candidate_finish=right["finish_reason"]))
    return dict(planned=len(ids),compared=compared,identical=compared-len(diffs),
                missing_base=sorted(ids.keys()-before.keys()),missing_candidate=sorted(ids.keys()-after.keys()),
                by_replica=groups,differences=diffs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("base",type=Path,help="run-isolated engine tokens.jsonl")
    p.add_argument("candidate",type=Path)
    p.add_argument("--routes",type=Path,help="run-isolated fixed routing already checked against both layouts")
    a=p.parse_args()
    print(json.dumps(compare(a.manifest,a.base,a.candidate,a.routes),indent=2))
