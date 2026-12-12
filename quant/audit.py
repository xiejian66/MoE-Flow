"""Independently verify expert coverage, packed shapes and unchanged dense weights."""
import argparse
import collections
import hashlib
import json
import re
import struct
from pathlib import Path

EXPERT=re.compile(r"model\.layers\.\d+\.mlp\.experts\.\d+\.(?:down|up|gate)_proj\.weight$")

def header(file):
    size,=struct.unpack("<Q", file.read(8))
    value=json.loads(file.read(size))
    value.pop("__metadata__",None)
    return size+8,value


def digest(file,start,entry):
    lo,hi=entry["data_offsets"]
    file.seek(start+lo)
    h=hashlib.sha256()
    remaining=hi-lo
    while remaining:
        chunk=file.read(min(remaining,8*1024*1024))
        if not chunk:
            raise IOError("unexpected end of tensor")
        h.update(chunk)
        remaining-=len(chunk)
    return h.digest()


def bytes_of(entry):
    lo,hi=entry["data_offsets"]
    return hi-lo


def verify(src,quant):
    sums=collections.Counter()
    counts=collections.Counter()
    for shard in sorted(src.glob("*.safetensors")):
        with shard.open("rb") as a,(quant/shard.name).open("rb") as b:
            a0,aa=header(a)
            b0,bb=header(b)
            expected=set()
            for name,entry in aa.items():
                if not EXPERT.fullmatch(name):
                    e=bb[name]
                    assert (e["dtype"],e["shape"])==(entry["dtype"],entry["shape"])
                    assert digest(a,a0,entry)==digest(b,b0,e), name
                    sums["unquantized"]+=bytes_of(e)
                    counts["unquantized"]+=1
                    expected.add(name)
                    continue
                n,k=entry["shape"]
                assert entry["dtype"]=="BF16" and k%128==0
                sums["original_experts"]+=bytes_of(entry)
                counts["expert_projections"]+=1
                for suffix,dtype,shape in (("packed","I32",[n,k//8]),("scale","BF16",[n,k//128]),("shape","I64",[2])):
                    key=name+"_"+suffix
                    e=bb[key]
                    assert (e["dtype"],e["shape"])==(dtype,shape),key
                    sums[suffix]+=bytes_of(e)
                    expected.add(key)
            assert set(bb)==expected,shard.name
    return {"counts":dict(counts),"bytes":dict(sums),"unquantized_payloads":"sha256-equal"}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("target",type=Path)
    args=p.parse_args()
    print(json.dumps(verify(args.source,args.target),indent=2))
