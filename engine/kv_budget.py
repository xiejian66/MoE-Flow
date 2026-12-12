"""Audit the actual per-stage KV tensors, scale values and terminal PP2 token capacity."""
import argparse
import json
from pathlib import Path
import re


def audit(root):
    env = dict(l.split("=",1) for l in (root/"launch.env").read_text().splitlines() if "=" in l)
    if env["layout"] != "pp2":
        raise ValueError("PP2 only")
    budget = env.get("MOE_K1_KV_BYTES","auto")
    order = env["CUDA_VISIBLE_DEVICES"].split(",")
    cards = list(map(int,env["physical_cards"].split(",")))
    log = (root/"serve.log").read_text(encoding="utf-8",errors="replace")
    capacities = {int(s.replace(",","")) for s in re.findall(r"GPU KV cache size: ([0-9,]+) tokens",log)}
    if len(capacities) != 1:
        raise ValueError("missing or inconsistent PP cache capacity")
    tokens, = capacities
    result = []
    for file in root.glob("kv-blocks-*.jsonl"):
        pid = file.stem.split("-")[-1]
        row, = map(json.loads,file.read_bytes().splitlines())
        uuid = "GPU-" + row["device_uuid"].removeprefix("GPU-")
        stage = order.index(uuid)
        group, = row["groups"]
        scales = list(map(json.loads,(root/f"kv-scales-{pid}.jsonl").read_bytes().splitlines()))
        if sorted(r["module"] for r in scales) != sorted(group["layer_names"]):
            raise ValueError("missing, extra or duplicate KV scale records")
        if {r["kv_cache_dtype"] for r in scales} != {env["MOE_K1_KV_DTYPE"]}:
            raise ValueError("cache dtype differs from launch")
        virtual_tokens = row["num_blocks"]*group["block_tokens"]
        if tokens > virtual_tokens or (budget != "auto" and tokens != virtual_tokens):
            raise ValueError("terminal capacity disagrees with pre-warmup cache limit")
        if tokens % group["block_tokens"]:
            raise ValueError("terminal capacity is not a multiple of block size")
        allocation = sum(row["tensor_bytes"])
        if budget != "auto" and allocation > int(budget):
            raise ValueError("KV tensor allocation exceeds byte budget")
        result.append(dict(stage=stage,physical=cards[stage],uuid=uuid,
                           layers=len(scales),backends=sorted({r["backend"] for r in scales}),
                           k_scales=sorted({v for r in scales for v in r["k_scale"]}),
                           v_scales=sorted({v for r in scales for v in r["v_scale"]}),
                           shape=row["layout"],pre_warmup_blocks=row["num_blocks"],
                           replica_blocks_after_warmup=tokens//group["block_tokens"],
                           block_tokens=group["block_tokens"],pre_warmup_tensor_bytes=allocation,
                           bytes_per_cached_token=allocation/virtual_tokens,
                           effective_replica_bytes_per_stage=allocation*tokens//virtual_tokens))
    if sorted(r["stage"] for r in result) != [0,1] or sum(r["layers"] for r in result)!=48:
        raise ValueError("expected 48 layers split over both PP stages")
    return dict(service=root.name,backend=env["attention_backend"],cache_dtype=env["MOE_K1_KV_DTYPE"],
                kv_budget_bytes_per_gpu=budget,replica_token_capacity=tokens,
                stages=sorted(result,key=lambda r:r["stage"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("service",type=Path,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    audited = [audit(s) for s in a.service]
    with a.out.open("x") as fp:
        json.dump(audited,fp,indent=2)
        fp.write("\n")
