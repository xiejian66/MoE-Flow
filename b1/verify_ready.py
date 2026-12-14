"""Standalone J check. No server, no weights. Use torchrun --nproc-per-node=2."""
import __future__
import argparse
import ast
from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
import time

import pp_ready as J


def patched(source):
    patches={}
    J.install(patches)
    result={}
    for name,parts in patches.items():
        path=source/("/".join(name.split(".")[1:])+".py")
        raw=path.read_bytes()
        J.require(sha256(raw).hexdigest()==J.SHA[name],f"wrong vLLM source {name}")
        s=raw.decode()
        for mark,add in parts:
            J.require(s.count(mark)==1,"missing source anchor")
            s=s.replace(mark,add+mark)
        compile(s,str(path),"exec")
        result[name]=s
    return result


def load_handler(source,torch,np,group):
    # Use the exact 0.34.0 PPHandler body. Only supply its ordinary dependencies.
    tree=ast.parse(patched(source)[J.PP])
    tree.body=[s for s in tree.body if not isinstance(s,(ast.Import,ast.ImportFrom))]
    g=dict(dataclass=dataclass,np=np,torch=torch,get_pp_group=lambda:group,
        current_platform=NS(is_xpu=lambda:False),deque=deque,__name__=__name__,
        async_tensor_h2d=lambda a,device:torch.as_tensor(a,device=device))
    exec(compile(tree,"pp_utils.py","exec",flags=__future__.annotations.compiler_flag),g)
    return g["PPHandler"]


def shape(t):
    if t<=10 or t%32>=6:
        return "decode"
    return ["empty","none","partial","cap","prefill","small"][t%32]


def batch(t,torch,np,device):
    typ=shape(t)
    n=1 if typ=="small" else 16+t%6
    idx=np.arange(n,dtype=np.int64)+32*(t%2)
    off=np.full(n,130+t,dtype=np.int32)
    lens=np.full(n,128,dtype=np.int32)
    cap=np.full(n,8192,dtype=np.int32)
    tokens=np.ones(n,dtype=np.int32)
    keep=np.ones(n,dtype=bool)
    if typ in ("none","partial","cap","prefill"):
        off[:]=0
        tokens[:]=128
        if typ=="none":
            tokens[:]=64
            keep[:]=False
        elif typ=="partial":
            tokens[::2]=64
            keep[::2]=False
        elif typ=="cap":
            cap[:]=129
            keep[:]=False
    pre=off<lens
    b=NS(num_reqs=n,num_tokens=int(tokens.sum()),num_tokens_after_padding=max(24,int(tokens.sum())),
        req_ids=[f"test-{i}-{t//32}" for i in idx],idx_mapping_np=idx,
        idx_mapping=torch.as_tensor(idx,device=device),num_computed_tokens_np=off,
        prefill_len_np=lens,max_seq_len_np=cap,is_prefilling_np=pre,num_scheduled_tokens=tokens,
        num_draft_tokens=0,has_prefill=bool(pre.any()),decode_graph_eligible=not pre.any(),
        has_structured_output_reqs=False)
    return b,keep,"PIECEWISE" if pre.any() else "FULL"


def run(source,root,steps,torch,np,dist,rank,device,primary,feedback):
    group=NS(world_size=2,last_rank=1,is_last_rank=bool(rank),
             make_sibling_device_group=lambda **kwargs:feedback)
    Handler=load_handler(source,torch,np,group)
    h=Handler(64,0,device)
    observed=[]
    class Check(J.Lane):
        def accept(self,stream):
            a,z=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record(stream)
            super().accept(stream)
            z.record(stream)
            if self.kind=="matched":
                observed.append((self.step,a,z))

    lane=Check(rank,dist.distributed_c10d._get_default_store(),torch.cuda,h,root,trace=True)
    h._b1_ready=lane
    # Instantiate and validate both communicators in the same order.
    f=torch.tensor([rank+1],device=device)
    dist.all_reduce(f,group=primary)
    dist.all_reduce(f,group=feedback)
    J.require(f.item()==6,"two-group warmup")
    dist.barrier()
    begin=time.monotonic_ns()//1000
    prior=[]
    fifo=deque([None,None])
    checks=[]
    expected_feedback=partial=cancelled=empty=0
    # No per-step host reads of GPU data. Drain the last two slots by ordinary
    # empty executions. Include synthetic PP1 GPU work and slow host submissions.
    for t in range(1,steps+3):
        active=t<=steps and shape(t)!="empty"
        for work in prior:
            work.wait()
        prior=[]
        lane.start()
        if not rank:
            item=fifo.popleft()
            fifo.append(None)
            if item is not None:
                src,idx,keep=item
                if src%13==0:
                    clear=np.ones_like(keep)
                    cancelled+=1
                elif src%5==0:
                    clear=np.arange(len(idx))%3==0
                    partial+=1
                else:
                    clear=np.zeros_like(keep)
                for index in idx[clear]:
                    h.on_req_idx_freed(index)
                mask=keep & ~clear
                want=bool(mask.any())
            else:
                want=False
            result=h.get_prev_sampled_outputs()
            J.require((result is not None)==want and len(h.queue)==2,"FIFO consume")
            if want:
                J.require(src==t-2 and result["draft_tokens"] is None,"source step")
                n=len(idx)
                ar=torch.arange(n,device=device,dtype=torch.int64)
                checks.extend([
                    (result["idx_mapping"]==torch.as_tensor(np.where(mask,idx,-1),device=device)).all(),
                    (result["sampled_tokens"][:,0]==src*101+ar).all(),
                    (result["num_sampled"]==((ar+src)%2)).all(),
                    (result["num_rejected"]==((ar+src)%3)).all()])
        if not active:
            empty+=1
            continue
        b,keep,mode=batch(t,torch,np,device)
        # Exercise both P2P operations before feedback. Keep the storage until
        # completion and use the received data as the sampling input.
        n=b.num_reqs
        if not rank:
            lane.prepare(b,mode)
            # Native vLLM orders the peer's H(T) issue after receipt of CPU
            # metadata. A bare NCCL irecv alone would let PP1 run ahead.
            word=torch.tensor([t],dtype=torch.int64,device="cpu")
            prior=[dist.isend(word,1)]
            send=[torch.full((24,2048),t*100,dtype=torch.int32,device=device),
                  torch.full((24,2048),t,dtype=torch.int32,device=device)]
            prior.extend([dist.isend(x,1,group=primary) for x in send])
            if t%4==0:
                time.sleep(.0006)
            all_decode=h.receive(b,recv_drafts=False)
            J.require(all_decode==bool(keep.all()),"all decode flag")
            J.require((h.queue[-1] is not None)==bool(keep.any()),"native reserved slot")
            if keep.any():
                fifo[-1]=(t,b.idx_mapping_np,keep)
        else:
            word=torch.empty(1,dtype=torch.int64,device="cpu")
            dist.recv(word,0)
            J.require(word.item()==t,"forward sequence")
            incoming=[torch.empty((24,2048),dtype=torch.int32,device=device) for _ in range(2)]
            works=[dist.irecv(x,0,group=primary) for x in incoming]
            for work in works:
                work.wait()
            lane.prepare(b,mode)
            if t>10 and t%16==15:
                time.sleep(.009)
            if t>10 and t%8==4:
                torch.cuda._sleep(6_000_000)
            ar=torch.arange(n,device=device,dtype=torch.int64)
            sample=(ar+incoming[0][:n,0]+incoming[1][:n,0]).reshape(n,1)
            h.broadcast(sample,((ar+t)%2).int(),((ar+t)%3).int(),b)
            J.require(h.sampled_tokens_broadcast==bool(keep.any()),"native broadcast flag")
        expected_feedback+=int(keep.any())
    torch.cuda.synchronize(device)
    if not rank:
        J.require(not any(h.queue) and not any(fifo),"tail not drained")
        J.require(bool(torch.stack(checks).all()),"feedback payload or cancellation mismatch")
    dist.barrier()
    # Only the standalone checker does these post-drain control sweeps.
    for _ in range(3):
        lane.service()
        dist.barrier()
    cutoff=time.monotonic_ns()//1000+1
    lane.snapshot()
    stats=J.audit(root,begin,cutoff)
    waits=[a.elapsed_time(z) for _,a,z in observed]
    row=dict(rank=rank,steps=steps,empty=empty,active=lane.state,reason=lane.reason,
        native_feedback=expected_feedback,checks=len(checks),cancelled=cancelled,partial=partial,
        stats=stats,counts=dict(lane.count),slots=lane.gen,local_device=str(device),
        uuid=str(torch.cuda.get_device_properties(device).uuid),max_gpu_gate_ms=max(waits,default=0),
        wait_samples=len(waits),wait_over_100us=sum(x>.1 for x in waits),
        torch_version=str(torch.__version__),nccl=list(torch.cuda.nccl.version()),
        sources={**J.SHA,**{p.name:sha256(p.read_bytes()).hexdigest() for p in
                 [Path(__file__),Path(J.__file__)]}})
    (root/f"rank-{rank}.json").write_text(json.dumps(row,indent=2)+"\n")
    J.require(lane.state=="active" and not stats["issue"] and not stats["partial"],"invalid handshake or evidence")
    J.require(stats["matched"]>=16 and stats["timed_out"]>=1 and stats["mask"]>=2,
              "need 16+ matches and both fallback types")
    J.require(min(lane.gen)>=2 and not lane.pending and not lane.busy,
              "insufficient pool reuse or undrained wait")
    if not rank:
        J.require(len(waits)==stats["matched"] and max(waits)>.1,"no positive wait under artificial GPU delay")
    # The IPC owner stays live until both synchronized ranks reach this barrier.
    dist.barrier()
    print(json.dumps(row),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=160)
    p.add_argument("--source",type=Path)
    args=p.parse_args()
    J.require(64<=args.steps<=1024,"expected 64..1024 steps")
    os.environ.update(MOE_LAYOUT="pp2",MOE_PP_MODE="native",B1_PP_TRANSPORT="off")
    import torch
    import torch.distributed as dist
    import numpy as np
    rank=int(os.environ["RANK"])
    J.require(int(os.environ["WORLD_SIZE"])==2 and rank==int(os.environ["LOCAL_RANK"])
              and torch.cuda.device_count()==2,"two local visible GPUs required")
    source=args.source or Path(find_spec("vllm").origin).parent
    patched(source)
    torch.set_num_threads(1)
    device=torch.device("cuda",rank)
    torch.cuda.set_device(device)
    timeout=timedelta(seconds=60)
    dist.init_process_group("gloo",timeout=timeout)
    try:
        if rank==0:
            args.out.mkdir(parents=True,exist_ok=False)
        dist.barrier()
        primary,feedback=[dist.new_group(ranks=[0,1],backend="nccl",timeout=timeout) for _ in range(2)]
        with torch.inference_mode():
            run(source,args.out,args.steps,torch,np,dist,rank,device,primary,feedback)
        dist.destroy_process_group(feedback)
        dist.destroy_process_group(primary)
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()
