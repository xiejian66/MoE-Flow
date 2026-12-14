"""Diagnostic-only PP stage device timing around model execution, after inbound copies."""
import hashlib
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
from threading import Thread
import time

import torch

from pp_codec import row_runs


def install(worker, group, directory):
    if os.environ.get("MOE_PP_PROFILE_COST") == "1":
        from profile_events import install as install_profile_events
        install_profile_events(os.environ["MOE_PP_TRACE_DIR"], group.rank_in_group)
    runner = worker.model_runner
    device = torch.device(runner.device)
    stage = group.rank_in_group
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    out = (path / f"forward-{stage}-{os.getpid()}.jsonl").open("x", buffering=1)
    sample_out = (path / f"sample-{stage}-{os.getpid()}.jsonl").open("x", buffering=1) if group.is_last_rank else None
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid)
    if not uuid.startswith("GPU-"):
        uuid = "GPU-" + uuid
    inventory = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,index,pci.bus_id",
                                         "--format=csv,noheader"], text=True)
    match = [(index, bus) for line in inventory.splitlines() for key,index,bus in
             [[col.strip() for col in line.split(",")]] if key.lower() == uuid.lower()]
    if len(match) != 1:
        raise RuntimeError(f"cannot match stage {stage} CUDA device UUID {uuid} to nvidia-smi")
    index,bus = match[0]
    queue = Queue()

    def drain():
        with torch.cuda.device(device):
            while True:
                first, last, rec, dest, field = queue.get()
                last.synchronize()
                rec[field] = first.elapsed_time(last)
                dest.write(json.dumps(rec) + "\n")

    Thread(target=drain, name=f"pp-stage-events-{stage}", daemon=True).start()
    tracing = (path / f"hook-{stage}-{os.getpid()}.log").open("x",buffering=1)
    seen=set()
    def note(label):
        if label not in seen:
            tracing.write(label+"\n")
            seen.add(label)
    note(f"installed {type(runner).__module__}.{type(runner).__qualname__}")
    original_prepare=runner.prepare_inputs
    current = None
    sampling = {}
    seq = 0

    def prepare(scheduler_output,batch_req_state,batch_desc,*args,**kwargs):
        nonlocal current, seq
        batch=original_prepare(scheduler_output,batch_req_state,batch_desc,*args,**kwargs)
        current=None
        if all(rid.startswith("_warmup_") for rid in batch.req_ids):
            return batch
        note("real prepare_inputs")
        seq += 1
        if stage==0 and os.environ.get("B1_PP_NODES")=="1" and seq in (810,842):
            # Profile only a small part of diagnostic warmup. No tracing in
            # any paired or formal run. Stop collection without ending service.
            begin=time.monotonic_ns()//1000
            if seq==810:
                torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
            else:
                torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop())
            tracing.write(f"nsys {seq} {begin} {time.monotonic_ns()//1000}\n")
        cached = scheduler_output.scheduled_cached_reqs
        offsets = dict(zip(cached.req_ids, cached.num_computed_tokens))
        offsets.update({req.req_id:req.num_computed_tokens for req in scheduler_output.scheduled_new_reqs})
        desc = sorted((rid, int(offsets[rid]), int(scheduler_output.num_scheduled_tokens[rid])) for rid in batch.req_ids)
        ident = hashlib.sha256(json.dumps(desc,separators=(",",":")).encode()).hexdigest()
        physical = int(batch.num_tokens_after_padding)
        flags = row_runs(batch, physical)
        prefill = sum(n for n,flag in flags if flag)
        rec = dict(stage=stage, physical_index=int(index), uuid=uuid, pci_bus_id=bus, batch_id=ident,
                   stage_step=seq, schedule=desc, prefill_rows=prefill,
                   decode_rows=int(batch.num_tokens)-prefill, physical_rows=physical, requests=len(desc),
                   graph_mode=batch_desc.cg_mode.name)
        current=rec
        if sample_out:
            sampling[id(batch)] = (batch,rec.copy())
        return batch

    def timed(fn,rec,label,dest,field,args,kwargs):
        note(label)
        if rec is None:
            return fn(*args,**kwargs)
        first=torch.cuda.Event(enable_timing=True)
        last=torch.cuda.Event(enable_timing=True)
        rec["call_site"]=label
        rec["host_begin_us"]=time.monotonic_ns()//1000
        first.record()
        value=fn(*args,**kwargs)
        last.record()
        rec["host_end_us"]=time.monotonic_ns()//1000
        queue.put((first,last,rec,dest,field))
        return value

    def wrap(owner,name,expected):
        target=getattr(owner,name)
        def invoke(*args,**kwargs):
            nonlocal current
            if current is None or current["graph_mode"]!=expected:
                return target(*args,**kwargs)
            rec,current=current,None
            return timed(target,rec,name,out,"forward_ms",args,kwargs)
        setattr(owner,name,invoke)

    runner.prepare_inputs=prepare
    wrap(runner.model,"forward","NONE")
    if runner.cudagraph_manager is not None:
        wrap(runner.cudagraph_manager,"run_fullgraph","FULL")
        wrap(runner.cudagraph_manager,"run_pw_graph","PIECEWISE")
    if sample_out:
        original_sample = runner.sample
        def sample(hidden_states, input_batch, *args, **kwargs):
            match=sampling.pop(id(input_batch),None)
            if match is None:
                return original_sample(hidden_states,input_batch,*args,**kwargs)
            return timed(original_sample,match[1],"sample",sample_out,"sample_ms",
                         (hidden_states,input_batch,*args),kwargs)
        runner.sample=sample
