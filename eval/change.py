"""Describe paired same-request changes for a single development replay or fixed main subset."""
import argparse
import json
import statistics as st
from pathlib import Path
from score import index,load,percentile


def main(a):
    base_manifest=index(load(a.base_manifest))
    candidate_manifest=index(load(a.candidate_manifest))
    subset=set(base_manifest) if a.subset is None else set(index(load(a.subset)))
    if not subset or not subset<=base_manifest.keys() or not subset<=candidate_manifest.keys():
        raise ValueError("missing paired IDs")
    fields=("arrival_offset_us","prompt_ids_sha256","input_tokens","max_tokens","ignore_eos")
    for rid in subset:
        if any(base_manifest[rid].get(k)!=candidate_manifest[rid].get(k) for k in fields):
            raise ValueError(f"workload mismatch: {rid}")
    b=index(load(a.base_scores))
    c=index(load(a.candidate_scores))
    summaries={}
    for metric in ("ttft_us","client_chunk_p95_us","server_itl_p95_us","server_tpot_us"):
        deltas=[c[rid][metric]-b[rid][metric] for rid in subset if rid in b and rid in c
                and b[rid].get(metric) is not None and c[rid].get(metric) is not None]
        summaries[metric]={"n":len(deltas),"median_paired_change":st.median(deltas) if deltas else None,
                           "p95_paired_change":percentile(deltas),"improved":sum(d<0 for d in deltas)}
    print(json.dumps({"intended":len(subset),"base_passes":sum(b.get(k,{}).get("passes",False) for k in subset),
                      "candidate_passes":sum(c.get(k,{}).get("passes",False) for k in subset),
                      "base_observed":len(b.keys() & subset),"candidate_observed":len(c.keys() & subset),
                      "paired_metrics":summaries},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-manifest",type=Path,required=True)
    p.add_argument("--candidate-manifest",type=Path,required=True)
    p.add_argument("--base-scores",type=Path,required=True)
    p.add_argument("--candidate-scores",type=Path,required=True)
    p.add_argument("--subset",type=Path)
    main(p.parse_args())
