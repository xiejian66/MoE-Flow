"""Alternate shapes through real PP methods while reusing the runner's staging buffers."""
import hashlib
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors

from pp_codec import MODES, WIDTH, row_runs


def input_batch(sample, physical_rows):
    return SimpleNamespace(req_ids=sample["request_ids"], num_reqs=len(sample["request_ids"]),
                           num_scheduled_tokens=np.asarray(sample["scheduled_rows"]),
                           query_start_loc_np=np.asarray(sample["query_offsets"]),
                           prefill_len_np=np.asarray(sample["prefill_len"]),
                           num_computed_prefill_tokens_np=np.asarray(sample["prefill_done"]),
                           num_tokens=sample["logical_rows"], num_tokens_after_padding=physical_rows,
                           num_draft_tokens=0, pcp=None, num_admitted_draft_tokens=None)


def synthetic(index, rows, logical):
    first=max(1,logical//2)
    sizes=[first,logical-first] if logical>first else [first]
    return dict(request_ids=[f"fixture-{index}-{i}" for i in range(len(sizes))],
                logical_rows=logical, scheduled_rows=sizes, query_offsets=[0,*np.cumsum(sizes).tolist()],
                prefill_len=[sizes[0],*([1] if len(sizes)>1 else [])],
                prefill_done=[0,*([1] if len(sizes)>1 else [])],
                hidden=torch.randn((rows,WIDTH),device="cuda",dtype=torch.bfloat16),
                residual=torch.randn((rows,WIDTH),device="cuda",dtype=torch.bfloat16))


def check(worker, methods, tp, rank, paths):
    fixtures=[]
    if paths:
        for path in paths:
            with path.open("rb") as f:
                digest=hashlib.file_digest(f,"sha256").hexdigest()
            fixtures.append((digest,torch.load(path,weights_only=True,map_location="cpu")))
    else:
        for index,(rows,logical) in enumerate(((1,1),(67,63),(4,3),(128,128),(33,31))):
            fixtures.append((f"synthetic-{index}",synthetic(index,rows,logical)))
    prepared=[]
    for source,sample in fixtures:
        h,r=sample["hidden"].cuda(),sample["residual"].cuda()
        dist.broadcast(h,0)
        dist.broadcast(r,0)
        batch=input_batch(sample,len(h))
        runs=row_runs(batch,len(h))
        values=h.float().view(len(h),-1,128)
        scale=(values.abs().amax(dim=-1,keepdim=True)/127).bfloat16()
        scale=torch.where(scale==0,1,scale)
        q=(values/scale).round().clamp(-127,127).to(torch.int8)
        all_hidden=(q.float()*scale).bfloat16().reshape_as(h)
        prefs=torch.tensor([f for n,f in runs for _ in range(n)],device=h.device)
        selective=torch.where(prefs[:,None],all_hidden,h)
        prepared.append((source,batch,h,r,selective,all_hidden))
    shapes=[len(case[2]) for case in prepared]
    if len(set(shapes))<2:
        raise ValueError("the sequence check needs at least two different physical row counts")
    buf_h,buf_r=(prepared[0][2].new_empty((max(shapes),WIDTH)) for _ in range(2))
    original=worker.model_runner.execute_model_state.input_batch
    sequence=[*range(len(prepared)),*reversed(range(len(prepared)))]
    results={}
    for mode in MODES:
        send,recv=methods[mode]
        previous=[]
        checks=[]
        for i in sequence:
            source,batch,h,r,selective,all_hidden=prepared[i]
            worker.model_runner.execute_model_state.input_batch=batch
            dst_h,dst_r=buf_h[:len(h)],buf_r[:len(h)]
            if rank==0:
                # The installed worker drains previous GPU sends before it
                # asks the model to overwrite its reusable forward buffers.
                for pending in previous:
                    pending.wait()
                dst_h.copy_(h)
                dst_r.copy_(r)
                handles=send({"hidden_states":dst_h,"residual":dst_r},all_gather_group=tp)
                previous=handles[1:]
            else:
                tensors,handles,callbacks=recv(all_gather_group=tp)
                ready=AsyncIntermediateTensors(tensors,handles,callbacks)
                dst_h.copy_(ready.tensors["hidden_states"])
                dst_r.copy_(ready.tensors["residual"])
                expected=selective if mode=="C1" else all_hidden if mode in ("C2","C3") else h
                # Device-side comparisons leave copying, NCCL and unpack asynchronous.
                checks.append(torch.logical_and((dst_h.view(torch.uint8)==expected.view(torch.uint8)).all(),
                                                (dst_r.view(torch.uint8)==r.view(torch.uint8)).all()))
        for pending in previous:
            pending.wait()
        if rank==1:
            actual=torch.stack(checks).tolist()
            if not all(actual):
                raise AssertionError((mode,[i for i,ok in enumerate(actual) if not ok]))
        dist.barrier(device_ids=[rank])
        results[mode]=len(sequence)
    worker.model_runner.execute_model_state.input_batch=original
    return dict(sources=[case[0] for case in prepared],rows=shapes,order=sequence,
                verified_receives_per_mode=results,buffer_rows=max(shapes))
