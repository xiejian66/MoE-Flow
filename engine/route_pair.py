"""Compare expert selections on identical forwarded token prefixes, separating order from membership."""
import argparse
import base64
import hashlib
import io
from itertools import combinations
import json
from pathlib import Path

import numpy as np


def capture(service):
    d=service.parent/(service.name+"-request")
    raw=(d/"response.json").read_bytes()
    response=json.loads(raw)
    first,=response["choices"]
    routes=np.load(io.BytesIO(base64.b64decode(first["routed_experts"],validate=True)),allow_pickle=False)
    prompt=response["prompt_token_ids"]
    output=first["token_ids"]
    forwarded=(prompt+output)[:-1]
    if routes.shape!=(len(forwarded),48,8):
        raise ValueError("routing shape differs from the actual model inputs")
    return dict(name=service.name,sha256=hashlib.sha256(raw).hexdigest(),
                routes=routes,prompt=prompt,output=output,forwarded=forwarded)


def compare(a,b):
    if a["prompt"]!=b["prompt"]:
        raise ValueError("different tokenized prompts")
    identical=0
    for x,y in zip(a["forwarded"],b["forwarded"]):
        if x!=y:
            break
        identical+=1
    n=len(a["prompt"])
    result=dict(services=[a["name"],b["name"]],responses=[a["sha256"],b["sha256"]],
                prompt_tokens=n,output_tokens=[len(a["output"]),len(b["output"])],
                identical_output_ids=a["output"]==b["output"],common_forwarded_prefix=identical)
    for label,lo,hi in (("prefill",0,n),("decode",n,identical)):
        if lo>=hi:
            result[label]=None
            continue
        x,y=a["routes"][lo:hi],b["routes"][lo:hi]
        ordered=np.all(x==y,axis=-1)
        common=(x[...,None]==y[...,None,:]).any(axis=-1).sum(axis=-1)
        diff=common<8
        changed=np.argwhere(diff)
        summary=dict(token_layer_pairs=diff.size,ordered_equal=int(ordered.sum()),
                     order_only_change=int(((~ordered)&(~diff)).sum()),
                     set_change=int(diff.sum()),average_shared_experts=float(common.mean()),
                     set_change_by_layer=diff.sum(axis=0).tolist())
        if len(changed):
            i,j=map(int,changed[0])
            summary["first_set_change"]=dict(offset=i+lo,token_id=a["forwarded"][i+lo],layer=j,
                                              selections=[x[i,j].tolist(),y[i,j].tolist()])
        result[label]=summary
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("services",nargs="+",type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    if len(set(args.services))<2:
        p.error("select at least two distinct captures")
    pairs=[compare(a,b) for a,b in combinations(map(capture,args.services),2)]
    with args.out.open("x") as fp:
        json.dump(dict(pairs=pairs,scope="One cold prompt per service. Decode comparison ends before the "
            "first different forwarded token. Equal generated text can coexist with different top-8 sets."),fp,indent=2)
        fp.write("\n")
