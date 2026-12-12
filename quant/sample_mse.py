"""Compare identical deterministic physical groups from all routed projections."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
from math import prod
from pathlib import Path
import re
import struct

import numpy as np


def headers(file):
    count, = struct.unpack("<Q",file.read(8))
    return count+8,json.loads(file.read(count))


def read_at(file,start,entry,offset,size):
    lo,hi=entry["data_offsets"]
    if offset<0 or offset+size>hi-lo:
        raise ValueError("sample index falls outside tensor")
    file.seek(start+lo+offset)
    data=file.read(size)
    if len(data)!=size:
        raise ValueError("partial tensor payload")
    return data


def bf16(data):
    return (np.frombuffer(data,dtype="<u2").astype("<u4")<<16).view("<f4")


def reconstruct(reader,name,group):
    file,start,header=reader
    scale=header[name+"_scale"]
    packed=header[name+"_packed"]
    if scale["dtype"]!="BF16" or packed["dtype"]!="I32":
        raise ValueError("expected BF16 scales and packed INT32")
    s=bf16(read_at(file,start,scale,group*2,2))[0]
    words=np.frombuffer(read_at(file,start,packed,group*64,64),dtype="<u4")
    nibbles=((words[:,None]>>np.arange(0,32,4,dtype="<u4"))&15).astype("f4").ravel()
    return (nibbles-8)*s


def sample(src,base,candidate,seed):
    pattern=re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")
    index=json.loads((src/"model.safetensors.index.json").read_text())["weight_map"]
    shards=defaultdict(list)
    for name,shard in index.items():
        if pattern.fullmatch(name):
            shards[shard].append(name)
    sums=defaultdict(lambda:np.zeros(4,dtype="float64"))
    sample_ids=hashlib.sha256()
    for shard,names in sorted(shards.items()):
        with ExitStack() as stack:
            readers=[]
            for directory in (src,base,candidate):
                fp=stack.enter_context((directory/shard).open("rb"))
                offset,head=headers(fp)
                readers.append((fp,offset,head))
            file,start,meta=readers[0]
            for name in sorted(names):
                entry=meta[name]
                if entry["dtype"]!="BF16" or entry["shape"][1]%128:
                    raise ValueError(f"unexpected original tensor {name}")
                n=prod(entry["shape"])//128
                digest=hashlib.sha256(f"{seed}/{name}".encode()).digest()
                group=int.from_bytes(digest[:8],"little")%n
                sample_ids.update(f"{name}/{group}\n".encode())
                r=bf16(read_at(file,start,entry,group*256,256)).astype("f8")
                sq=[float(np.square(reconstruct(reader,name,group)-r).sum()) for reader in readers[1:]]
                match=pattern.fullmatch(name)
                for key in ("all",f"layer.{match[1]}",f"projection.{match[3]}"):
                    sums[key]+=(1,sq[0],sq[1],int(sq[1]>sq[0]))
    cfg=json.loads((src/"config.json").read_text())
    expected=cfg["num_hidden_layers"]*cfg["num_experts"]*3
    if sums["all"][0]!=expected:
        raise ValueError("incomplete coverage of routed projections")
    return dict(method="one 128-coefficient group per expert projection; same sampled group for both exports",
        selection="little-endian first 64 bits of SHA256(seed/name) modulo group count",
        seed=seed,sampled_name_and_group_sha256=sample_ids.hexdigest(),
        results={k:dict(groups=int(n),coefficients=int(n)*128,baseline_mse=a/(n*128),
                        candidate_mse=b/(n*128),groups_with_larger_candidate_mse=int(worse))
                 for k,(n,a,b,worse) in sorted(sums.items())})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","baseline","candidate"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--seed",type=int,default=32871)
    args=parser.parse_args()
    print(json.dumps(sample(args.source,args.baseline,args.candidate,args.seed),indent=2))
