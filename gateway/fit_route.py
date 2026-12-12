"""Fit S1 on development-only, run-isolated gateway admissions and committed tokens."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def fit(args):
    hardware=json.loads(args.capacity.read_text())  # replica -> measured usable KV token slots
    stages=json.loads(args.aux_stages.read_text()) if args.aux_stages else None
    by_replica={}
    sources={}
    for directory in args.assembled:
        score=json.loads((directory/"score.json").read_text())
        if score["workload"]!="development" or not score["send_valid"] or not score["matched_engine"]:
            raise ValueError(f"expected a valid, matched development run at {directory}")
        sources[str(directory)]={name:hashlib.sha256((directory/name).read_bytes()).hexdigest()
                                 for name in ("routes.jsonl","tokens.jsonl","score.json")}
        tokens={r["request_id"]:r for r in records(directory/"tokens.jsonl")}
        for r in records(directory/"routes.jsonl"):
            t=tokens.get(r["request_id"],{}).get("token_times_us",[])
            if len(t)<2 or not r["input_tokens"]:
                continue
            chosen=r["replica"]
            state=next(s for s in r["snapshot"] if s["name"]==chosen)
            ttft=(t[0]-r["server_us"])/1000
            if ttft<=0:
                continue
            by_replica.setdefault(chosen,[]).append((
                r["input_tokens"],state["pending_prompt"],state["active"],
                ttft,float(np.quantile(np.diff(t),.95))/1000))
    result={}
    audit={}
    for replica,cap in hardware.items():
        data=np.array(by_replica.get(replica,[]),dtype=float)
        if len(data)<8:
            raise ValueError(f"insufficient matched development records for {replica}")
        size,pending,active,ttft,gap=data.T
        # The response variable includes engine queuing and the full prefill path.
        ones=np.ones(len(size))
        ttft_coef,_=nnls(np.column_stack((ones,size,pending,active)),ttft)
        slope=ttft_coef[1]
        if slope<=0:
            raise ValueError(f"development run has no identifiable prompt slope for {replica}")
        decode_coef,_=nnls(np.column_stack((ones,active)),gap)
        config=dict(kv_capacity_tokens=cap, chunk_tokens=args.chunk, kv_reserve_tokens=args.reserve,
                    itl_slo_ms=100,decode_base_ms=float(decode_coef[0]),
                    decode_ms_per_seq=float(decode_coef[1]),prefill_stage_tok_s=[1000/slope],
                    ttft_intercept_ms=float(ttft_coef[0]), admission_ms_per_token=float(slope),
                    pending_ms_per_token=float(ttft_coef[2]), active_ttft_ms=float(ttft_coef[3]))
        if replica=="aux" and stages and stages.get("prefill_stage_tok_s"):
            rates=stages["prefill_stage_tok_s"]
            if len(rates)!=2 or any(not np.isfinite(s) or s<=0 for s in rates):
                raise ValueError("invalid two-stage prefill calibration")
            config["prefill_stage_tok_s"]=rates
            # Keep the observed device costs at graph-size transitions. The
            # fitted large-prompt slopes do not describe a 64-row graph replay.
            stage_table = []
            for stratum in stages["strata"]:
                if stratum["requests"] != 1 or not stratum["fresh_prompt"]:
                    continue
                left, right = (stage["points"] for stage in stratum["stages"])
                for x, y in zip(left, right, strict=True):
                    if x["rows"] != y["rows"]:
                        raise ValueError("mismatched stage calibration rows")
                    stage_table.append(dict(rows=x["rows"], graphs=stratum["graph_modes"],
                                            stage_ms=[x["median_ms"], y["median_ms"]], samples=x["n"]))
            config["stage_cost_table"]=sorted(stage_table, key=lambda s:s["rows"])
            # One prompt crosses both stages. Once the pipeline is filled, the
            # slower stage constrains admission throughput. Keep the excess
            # observed service cost for work outside the forward spans.
            config["admission_ms_per_token"]=max(float(slope),sum(1000/s for s in rates))
            config["pending_ms_per_token"]=max(float(ttft_coef[2]),1000/min(rates))
            config["stage_source"]=str(args.aux_stages)
        result[replica]=config
        audit[replica]=dict(records=len(size), observed_active_range=[float(active.min()),float(active.max())],
                            input_range=[float(size.min()),float(size.max())],calibration="replica ingress to final token hook")
    with args.out.open("x") as f:
        json.dump(result,f,indent=2)
    args.out.with_suffix(".audit.json").write_text(json.dumps(
        dict(samples=audit, sources=sources, capacity=str(args.capacity),
             aux_stages=str(args.aux_stages) if args.aux_stages else None),indent=2)+"\n")
    print(json.dumps(audit))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("assembled",type=Path,nargs="+")
    p.add_argument("--capacity",type=Path,required=True)
    p.add_argument("--aux-stages",type=Path,help="paired PP forward measurements from cuda/fit_stages.py")
    p.add_argument("--chunk",type=int,required=True)
    p.add_argument("--reserve",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    fit(p.parse_args())
