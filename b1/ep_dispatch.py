"""Unequal-width EP6 dispatch. BF16, routing weights and IDs keep their bit patterns."""
from pathlib import Path
import json
import os
import sys
import time

MOD = "vllm.distributed.device_communicators.cuda_communicator"


def install(patches):
    if os.getenv("MOE_LAYOUT") != "ep6" or os.getenv("B1_EP_PACK") != "1":
        raise ValueError("requires EP6")
    if MOD in sys.modules:
        raise RuntimeError("EP hook must be installed before vLLM import")
    target = ('        if dim != 0:\n'
              '            raise NotImplementedError("only dim 0 all-gatherv is supported")')
    patches.setdefault(MOD,[]).append((target,(
        '        if dim == 0 and isinstance(input_,list) and sizes is not None:\n'
        '            from ep_dispatch import dispatch\n'
        '            merged = dispatch(self, input_, sizes)\n'
        '            if merged is not None:\n'
        '                return merged\n')))


def eligible(world, count, sizes):
    # Only use shared DP metadata and contract-wide field count. Never use
    # local stride, availability, shape or free memory to select a collective.
    return (world==6 and count in (2,3) and len(sizes)==6
            and 0 < min(sizes) < 32 <= max(sizes) <= 256)


def transfer(comm, xs, sizes):
    import torch
    n = sizes[comm.rank_in_group]
    # These are model-specific invariants, not local fallback decisions.
    # No exception handler retries a collective after submission.
    widths = tuple(t.shape[1] if t.ndim==2 else None for t in xs)
    if (widths not in ((2048,128),(2048,8,8))
            or xs[0].dtype != torch.bfloat16
            or xs[1].dtype not in (torch.bfloat16,torch.float32)
            or (len(xs)==3 and xs[2].dtype not in (torch.int32,torch.int64))
            or any(t.ndim!=2 or t.shape[0]!=n or t.device!=xs[0].device for t in xs)):
        raise RuntimeError("unexpected Qwen3 dispatch ABI")
    offsets = tuple(t.element_size()*t.shape[1] for t in xs)
    payload = torch.cat([t.contiguous().view(torch.uint8) for t in xs], dim=1)
    # Tensor input re-enters the original implementation; no recursive list hook.
    data = comm.all_gatherv(payload,dim=0,sizes=sizes)
    if data.dtype!=torch.uint8 or data.shape!=(sum(sizes),sum(offsets)):
        raise RuntimeError("packed output geometry changed")
    pieces = data.split(offsets,dim=1)
    return [f.view(t.dtype).contiguous() for f,t in zip(pieces,xs,strict=True)]


_log = None
_calls = 0
_prev = None
_seq = _first = 0


def dispatch(comm, xs, sizes):
    global _log, _calls, _prev, _seq, _first
    if not eligible(comm.world_size,len(xs),sizes):
        if _calls:
            raise RuntimeError("EP6 packed group interrupted")
        return None
    # Observe one record per 48 matching host submissions. No device read.
    key=(comm.rank_in_group, tuple(sizes), tuple((x.shape[1] if x.ndim==2 else None,str(x.dtype)) for x in xs))
    if not _calls:
        _first=time.monotonic_ns()//1000
        _prev=key
    elif _prev!=key:
        raise RuntimeError("EP6 contract changed inside a 48-layer pass")
    result = transfer(comm,xs,sizes)
    _calls += 1
    if _calls==48:
        _calls=0
        _seq+=1
        if _log is None:
            name = Path(os.environ["MOE_EVENT_DIR"])/f"ep-pack-{os.getpid()}.jsonl"
            _log=name.open("x",buffering=1)
        _log.write(json.dumps(dict(seq=_seq,first_us=_first,us=time.monotonic_ns()//1000,rank=key[0],sizes=key[1],
             fields=key[2],calls=48,row_bytes=sum(t.element_size()*t.shape[1] for t in xs)),
             separators=(",",":"))+"\n")
    return result


def audit(root,start,stop):
    by_rank={}
    for p in sorted(root.glob("ep-pack-*.jsonl")):
        with p.open() as fp:
            lines=list(map(json.loads,fp))
        if not lines:
            continue
        rank=lines[0]["rank"]
        if rank in by_rank or any(r["rank"]!=rank or r["calls"]!=48 or r["seq"]!=i+1
                or r["first_us"]>r["us"] or len(r["sizes"])!=6 for i,r in enumerate(lines)):
            raise ValueError("invalid EP dispatch rank or sequence")
        by_rank[rank]=lines
    if not by_rank:
        return dict(matched=0,reason="no unequal-width host dispatches")
    if set(by_rank)!=set(range(6)) or len({len(v) for v in by_rank.values()})!=1:
        raise ValueError("uneven EP dispatch log coverage")
    matched=boundary=total_bytes=0
    first=last=None
    for group in zip(*(by_rank[i] for i in range(6)),strict=True):
        ref=group[0]
        if any(r[k]!=ref[k] for r in group for k in ("sizes","fields","row_bytes","seq","calls")):
            raise ValueError("EP dispatch contract differs by rank")
        t0=min(r["first_us"] for r in group)
        t1=max(r["us"] for r in group)
        if start<=t0 and t1<stop:
            matched+=1
            total_bytes+=sum(ref["sizes"])*ref["row_bytes"]*ref["calls"]
            if first is None:
                first=ref
            last=ref
        elif t1>=start and t0<stop:
            boundary+=1
    return dict(matched=matched,boundary=boundary,recorded=len(by_rank[0]),
                calls_per_rank=48*matched,first=first,last=last,
                logical_gathered_bytes_per_rank=total_bytes)
