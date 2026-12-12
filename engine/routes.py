"""Decode native nonstreaming vLLM routed_experts and join with actual EP owners."""
import argparse
import base64
import io
import json
import re
from pathlib import Path
import numpy as np


def numeric_loads(counts):
    return {"max":int(counts.max()),"max_ranks":np.flatnonzero(counts==counts.max()).tolist(),
            "min":int(counts.min()),"min_ranks":np.flatnonzero(counts==counts.min()).tolist()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("response", type=Path)
    p.add_argument("engine_run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--tokenizer",type=Path,help="optional local tokenizer.json for readable examples")
    args=p.parse_args()
    response=json.loads(args.response.read_text(encoding="utf-8"))
    choice=response["choices"][0]
    data=np.load(io.BytesIO(base64.b64decode(choice["routed_experts"],validate=True)),allow_pickle=False)
    if (not np.issubdtype(data.dtype,np.integer) or data.ndim!=3 or
            data.shape[1:]!=(48,8) or data.shape[0]==0 or np.any(data<0) or np.any(data>=128)):
        raise ValueError(f"unexpected routes: {data.shape}")
    if np.any(np.diff(np.sort(data,axis=-1),axis=-1)==0):
        raise ValueError("duplicate top-k assignments")
    owners={}
    for path in args.engine_run.glob("expert-map-*.jsonl"):
        for line in path.read_text().splitlines():
            row=json.loads(line)
            for _,gid in re.findall(r"(\d+)->(\d+)",row["local_to_global"]):
                gid=int(gid)
                if gid in owners and owners[gid]!=row["ep_rank"]:
                    raise ValueError("conflicting owner")
                owners[gid]=row["ep_rank"]
    if owners and set(owners)!=set(range(128)):
        raise ValueError("incomplete owner map")
    hist=np.stack([np.bincount(data[:,l,:].ravel().astype(int),minlength=128) for l in range(48)])
    token=data[0,0,:].tolist()
    result={"source":args.response.name,"request_id":response["id"],"routing_shape":data.shape,
            "token_0_layer_0_experts":token,"observed_per_layer_counts":hist.tolist()}
    prompt=response.get("prompt_token_ids")
    sampled=choice.get("token_ids")
    if prompt is not None and sampled is not None:
        forwarded=(prompt+sampled)[:-1]
        if len(forwarded)!=len(data):
            raise ValueError("number of forwarded token IDs disagrees with native routing length")
        result["token_0_id"]=forwarded[0]
        result["prompt_rows"]=min(len(prompt),len(forwarded))
        result["generated_rows"]=len(forwarded)-result["prompt_rows"]
        tokenizer=None
        if args.tokenizer:
            from tokenizers import Tokenizer
            tokenizer=Tokenizer.from_file(str(args.tokenizer))
        result["token_examples"]=[]
        for offset in sorted({0,min(12,len(prompt)-1),len(prompt)}):
            if not 0<=offset<len(forwarded):
                continue
            ids=data[offset,0].tolist()
            row={"offset":offset,"phase":"prompt" if offset<len(prompt) else "generated",
                 "token_id":forwarded[offset],"layer":0,"top8":ids}
            if tokenizer is not None:
                row["decoded_text"]=tokenizer.decode([forwarded[offset]],skip_special_tokens=False)
                row["vocab_piece"]=tokenizer.id_to_token(forwarded[offset])
            if owners:
                row["ep_rank_per_expert"]=[owners[i] for i in ids]
            result["token_examples"].append(row)
    if owners:
        result["token_0_layer_0_owners"]=[owners[e] for e in token]
        result["observed_per_layer_rank_counts"]=[
            [int(sum(v for e,v in enumerate(row) if owners[e]==r)) for r in range(max(owners.values())+1)]
            for row in hist]
        rank_counts=np.sum(result["observed_per_layer_rank_counts"],axis=0)
        result["rank_expert_assignments_total"]=rank_counts.tolist()
        result["observed_per_layer_rank_extrema"]=[
            numeric_loads(np.asarray(counts)) for counts in result["observed_per_layer_rank_counts"]]
        result["busiest_rank_ids"]=np.flatnonzero(rank_counts==rank_counts.max()).tolist()
        result["least_busy_rank_ids"]=np.flatnonzero(rank_counts==rank_counts.min()).tolist()
        result["busiest_over_least"]=float(rank_counts.max()/rank_counts.min()) if rank_counts.min() else None
    step_m = []
    coverage = np.zeros(len(data),dtype=int)
    for path in sorted(args.engine_run.glob("route-steps-*.jsonl")):
        for line in path.read_text().splitlines():
            rec=json.loads(line)
            for req in rec["requests"]:
                rid=response["id"]
                if not (req["request_id"]==rid or req["request_id"].startswith(rid+"-") or
                        req.get("external_request_id")==rid):
                    continue
                first=req["start"]
                last=min(first+req["rows"],len(data))
                if first>=last:
                    continue
                coverage[first:last]+=1
                per_expert=np.stack([np.bincount(data[first:last,l,:].ravel().astype(int),minlength=128)
                                     for l in range(48)])
                sizes,freq=np.unique(per_expert,return_counts=True)
                step_m.append({"pid":rec["pid"],"scheduler_step":rec["step"],"request_rows":[first,last],
                               "scheduled_requests_at_source":len(rec["requests"]),
                               "prompt_rows":max(0,min(last,req["prompt_tokens"])-first),
                               "histogram_M_over_layer_expert_pairs":dict(zip(map(int,sizes),map(int,freq)))})
                if owners:
                    layer_rank=np.zeros((48,max(owners.values())+1),dtype=np.int64)
                    for expert,rank in owners.items():
                        layer_rank[:,rank]+=per_expert[:,expert]
                    step_m[-1]["zero_rank_layer_pairs"]=int(np.count_nonzero(layer_rank==0))
                    step_m[-1]["layer0_rows_per_rank"]=layer_rank[0].tolist()
    if step_m:
        if not np.all(coverage==1):
            raise ValueError("scheduler offsets did not cover each returned routing position exactly once")
        result["request_expert_M_by_actual_source_step"]=step_m
    args.out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")

if __name__=="__main__":
    main()
