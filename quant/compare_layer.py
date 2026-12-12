"""Compare two first-layer W4 exports with the same BF16 MoE on fixed probe inputs."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


def unpack(reader, prefix):
    packed = reader.get_tensor(prefix + "_packed")
    scales = reader.get_tensor(prefix + "_scale").float()
    shape = tuple(reader.get_tensor(prefix + "_shape").tolist())
    shifts = 4 * torch.arange(8)
    q = ((packed.unsqueeze(-1) >> shifts) & 15).float().sub(8)
    return (q.reshape(*scales.shape,128) * scales.unsqueeze(-1)).reshape(shape)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("original",type=Path)
    p.add_argument("baseline",type=Path)
    p.add_argument("candidate",type=Path)
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    gen=torch.Generator().manual_seed(32871)
    cfg=json.loads((args.original/"config.json").read_text())
    hsize,n_experts,k=cfg["hidden_size"],cfg["num_experts"],cfg["num_experts_per_tok"]
    idx=json.loads((args.original/"model.safetensors.index.json").read_text())["weight_map"]
    prefix="model.layers.0.mlp."
    names=[key for key in idx if key.startswith(prefix)]
    assert len({idx[key] for key in names})==1
    shard=idx[names[0]]
    with ExitStack() as stack:
        readers=[stack.enter_context(safe_open(directory/shard,framework="pt"))
                 for directory in (args.original,args.baseline,args.candidate)]
        x=torch.randn(32,hsize,generator=gen)
        gate=readers[0].get_tensor(prefix+"gate.weight").float()
        prob=(x@gate.T).softmax(-1)
        values,ids=prob.topk(k)
        values=values/values.sum(-1,keepdim=True)
        results=[torch.zeros_like(x) for _ in readers]
        sum_squared=[0.,0.]
        count=0
        for expert in range(n_experts):
            rows,slot=torch.where(ids==expert)
            matrices=[{} for _ in readers]
            for proj in ("gate","up","down"):
                name=f"{prefix}experts.{expert}.{proj}_proj.weight"
                mats=[readers[0].get_tensor(name).float(),*(unpack(r,name) for r in readers[1:])]
                count+=mats[0].numel()
                for i in range(2):
                    sum_squared[i]+=(mats[i+1]-mats[0]).square().sum().item()
                for which,w in enumerate(mats):
                    matrices[which][proj]=w
            if not len(rows):
                continue
            for y,w in zip(results,matrices):
                intermediate=F.silu(x[rows] @ w["gate"].T) * (x[rows] @ w["up"].T)
                y.index_add_(0,rows,(intermediate @ w["down"].T) * values[rows,slot,None])
        out={"seed":32871,"tokens":len(x),"dtype":"FP32 reference over BF16 weights",
             "input":"synthetic normal hidden after RMSNorm, actual first layer gate",
             "router_top8":ids.tolist(),"weights_compared":count}
        for i,label in enumerate(("baseline","candidate")):
            errs=results[1+i]-results[0]
            out[label]={"projection_weight_mse":sum_squared[i]/count,
                        "moe_output_relative_l2":(errs.norm()/results[0].norm()).item(),
                        "per_token_rel_l2": (errs.norm(dim=1)/results[0].norm(dim=1)).tolist()}
        print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
