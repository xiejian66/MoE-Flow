"""Validate observed PP stage callbacks and recover actual per-token expert IDs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def load(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def main(service,response,out):
    reply=json.loads(response.read_text(encoding="utf-8"))
    prompt=reply["prompt_token_ids"]
    forwarded=(prompt+reply["choices"][0]["token_ids"])[:-1]
    root=service/"pp-routes"
    stages=[{r["offset"]:r for r in load(root/f"stage-{s}.jsonl")} for s in (0,1)]
    if stages[0].keys()!=stages[1].keys():
        raise ValueError("the two stages did not record the same real steps")
    engine_steps={}
    for p in (service/"pp-stage-events").glob("forward-0-*.jsonl"):
        for r in load(p):
            if len(r["schedule"])==1:
                rid,offset,n=r["schedule"][0]
                engine_steps[rid,offset]=r["graph_mode"]
    hist=np.zeros((48,128),dtype=np.int64)
    observations=[]
    missing=[]
    for offset in sorted(stages[0]):
        pair=[stage[offset] for stage in stages]
        if pair[0]["internal_id"]!=pair[1]["internal_id"] or pair[0]["rows"]!=pair[1]["rows"]:
            raise ValueError("PP stages disagree on the request or row extent")
        mode=engine_steps.get((pair[0]["internal_id"],offset))
        if not all("file" in r for r in pair):
            missing.append({"offset":offset,"rows":pair[0]["rows"],"mode":mode})
            continue
        layers=[l for r in pair for l in r["layer_ids"]]
        if sorted(layers)!=list(range(48)):
            raise ValueError("the two stages must cover each actual model layer exactly once")
        arrays=[]
        for r in pair:
            path=root/r["file"]
            if (hashlib.sha256(path.read_bytes()).hexdigest()!=r["sha256"] or r["duplicate_layers"] or
                    r["custom_row_restorer"] or not r["unique_top8"] or not 0<=r["minimum"]<=r["maximum"]<128):
                raise ValueError("routing sample failed integrity or index checks")
            arrays.append(np.load(path,allow_pickle=False))
        data=np.concatenate(arrays,axis=1)[:,np.argsort(layers),:]
        if data.shape!=(pair[0]["rows"],48,8) or offset+len(data)>len(forwarded):
            raise ValueError("routing rows disagree with the actual forwarded sequence")
        per_expert=np.stack([np.bincount(data[:,l,:].ravel().astype(int),minlength=128) for l in range(48)])
        sizes,freq=np.unique(per_expert,return_counts=True)
        hist+=per_expert
        observations.append({"offset":offset,"rows":len(data),"mode":mode,
            "first_token_id":forwarded[offset],"first_token_layer0_experts":data[0,0].tolist(),
            "first_token_layer24_experts":data[0,24].tolist(),
            "M_histogram":dict(zip(map(int,sizes),map(int,freq)))})
    out.write_text(json.dumps(dict(service=service.name,external_id=reply["id"],prompt_tokens=len(prompt),
         observed_steps=observations,unobserved_steps=missing,total_per_layer_expert=hist.tolist()),indent=2)+"\n")
    if not observations:
        raise ValueError("no complete 48-layer PP route sample was observed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("service","response","out"):
        p.add_argument(n,type=Path)
    a=p.parse_args();main(a.service,a.response,a.out)
