"""Document-paired QA differences by prompt length and fixed baseline answer lengths."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
from quality import aggregate, documents
from score import index, load, percentile


def intervals(base, candidate, complete):
    if len(base)<2:
        return None, None
    rng=random.Random(20261211)
    f1, nll=[], []
    for _ in range(2000):
        ids=rng.choices(range(len(base)),k=len(base))
        f1.append(sum(candidate[i]["f1"]-base[i]["f1"] for i in ids)/len(ids))
        if complete:
            nll.append(sum(candidate[i]["nll_sum"]-base[i]["nll_sum"] for i in ids)/sum(base[i]["n"] for i in ids))
    def ci(data):
        return [percentile(data,.025),percentile(data,.975)] if data else None
    return ci(f1),ci(nll)


def compare(baseline, candidate):
    b=index(load(baseline))
    c=index(load(candidate))
    if not b or b.keys()!=c.keys():
        raise ValueError("stratification requires the same nonempty request cohort")
    strata=defaultdict(list)
    for rid,r in b.items():
        trial=c[rid]
        if any(r[k]!=trial[k] for k in ("doc_id","sample_id","prefix_sha256","input_tokens","answers")):
            raise ValueError(f"paired prompt or reference mismatch: {rid}")
        if r["n_ref"] and trial["n_ref"] and (r["answer_ids"]!=trial["answer_ids"] or r["n_ref"]!=trial["n_ref"]):
            raise ValueError(f"paired reference IDs differ: {rid}")
        strata["all","all"].append(rid)
        strata["input","1-2048" if r["input_tokens"]<=2048 else "2049+"].append(rid)
        n=r["n_ref"]
        strata["reference","unknown" if not n else "1-8" if n<=8 else "9-16" if n<=16 else "17-32" if n<=32 else "33+"].append(rid)
        n=r.get("completion_tokens") if r["status"]=="success" else None
        strata["baseline_output","unknown" if n is None else "0-32" if n<=32 else "33-128" if n<=128 else "129+"].append(rid)
    for (metric,label),ids in strata.items():
        ref,trial=(documents([rows[i] for i in ids]) for rows in (b,c))
        pairs=sum(b[i]["status"]==c[i]["status"]=="success" and b[i]["n_ref"]>0 and c[i]["n_ref"]>0 for i in ids)
        complete=pairs==len(ids)
        bf,cf=aggregate(ref),aggregate(trial)
        ci_f1,ci_nll=intervals(ref,trial,complete)
        yield dict(axis=metric,bucket=label,questions=len(ids),documents=len(ref),complete_pairs=pairs,
                   baseline_f1=bf["f1"],candidate_f1=cf["f1"],delta_f1=cf["f1"]-bf["f1"],f1_ci=ci_f1,
                   reference_tokens=bf["reference_tokens"],baseline_nll=bf["nll_nats_per_token"],
                   candidate_nll=cf["nll_nats_per_token"],
                   delta_nll=cf["nll_nats_per_token"]-bf["nll_nats_per_token"] if complete else None,nll_ci=ci_nll)


def write_table(rows,out):
    with out.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline","candidate","out"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    write_table(list(compare(args.baseline,args.candidate)),args.out)
