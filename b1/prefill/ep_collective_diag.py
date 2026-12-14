"""Opt-in vLLM 0.34.0 EP6 Pprobe sidecar. Retains host metadata only."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import sys

GPU = "vllm.v1.worker.gpu."
COMM = "vllm.distributed.device_communicators.cuda_communicator"
LIMIT = 2
# With 5..8 decoders and one 127/128 prompt these five bands are disjoint.
BANDS = ((132,136,"whole"),(101,104,"head_96"),(36,40,"tail_96"),
         (85,88,"head_80"),(52,56,"tail_80"))


def kind(widths):
    ordered = sorted(widths)
    if len(ordered)!=6 or ordered[0]<5 or ordered[-2]>8:
        return None
    if ordered[-1]<=8:
        return "decode"
    return next((k for lo,hi,k in BANDS if lo<=ordered[-1]<=hi),None)


def tensor_signature(t):
    # Never retain tensors, call data_ptr(), copy tensors or inspect device values.
    return (tuple(t.shape),tuple(t.stride()),str(t.dtype),t.element_size())


class Sample:
    def __init__(self):
        self.calls = Counter()
        self.paths = Counter()

    def observe(self,op,comm,values,dim,sizes):
        if comm.world_size!=6:
            return
        tensors = values if isinstance(values,(list,tuple)) else (values,)
        meta = tuple(tensor_signature(t) for t in tensors)
        self.calls[(op,comm.unique_name,comm.rank_in_group,dim,
                    None if sizes is None else tuple(sizes),meta)] += 1

    def describe(self):
        entries = []
        for (op,group,rank,dim,sizes,meta),count in self.calls.items():
            entries.append(dict(op=op,group=group,comm_rank=rank,dim=dim,sizes=sizes,count=count,
                tensors=[dict(shape=shape,stride=stride,dtype=dtype,itemsize=item)
                         for shape,stride,dtype,item in meta]))
        return dict(calls=entries,paths=dict(self.paths))


class Observer:
    def __init__(self):
        self.active = None
        self.captures = {}
        self.capture_key = None
        self.frame = None
        self.chosen = Counter()
        self.totals = Counter()
        self.stream = None
        self.emitted = set()

    def begin_capture(self,manager,desc):
        # Profile-only graphs are discarded; do not associate them with real replays.
        if manager._capture_mem_samples is not None or manager._max_full_descs_to_capture is not None:
            return
        key = desc.cg_mode.name,desc.num_tokens
        if (desc.num_active_loras or desc.num_ubatches!=1 or
                key not in {("FULL",8),("PIECEWISE",40),("PIECEWISE",56),
                            ("PIECEWISE",88),("PIECEWISE",104)}):
            return
        self.capture_key = key
        self.active = Sample()

    def end_capture(self):
        # Invoked before the next warmup or after the last CUDA graph context.
        if self.capture_key is not None:
            self.captures[self.capture_key] = self.active.describe()
            self.active = None
            self.capture_key = None

    def begin_step(self,journal,rank,desc,profile):
        if profile or journal.pending is None or self.capture_key is not None:
            return
        owner,widths,_,queries = journal.pending
        bucket = kind(widths)
        if (rank!=owner or bucket is None or self.chosen[bucket]>=LIMIT
                or desc.num_ubatches!=1 or desc.num_active_loras):
            return
        if (bucket=="decode") != (-1 not in queries):
            return
        self.chosen[bucket] += 1
        mode = desc.cg_mode.name
        self.frame = dict(schema=1,seq=journal.seq,rank=rank,pid=os.getpid(),kind=bucket,
                          sample=self.chosen[bucket],requested=widths,mode=mode,width=desc.num_tokens)
        self.active = Sample()

    def end_step(self):
        if self.frame is None:
            return
        e,sample = self.frame,self.active
        self.frame = self.active = None
        e["host"] = sample.describe()
        self.totals.update({key:sum(v for k,v in sample.calls.items() if k[0]==key)
                            for key in ("ag","rs")})
        e["sampled_host_total"] = dict(self.totals)
        e["execution"] = {"NONE":"eager","FULL":"full_replay",
                          "PIECEWISE":"piecewise_runtime"}[e["mode"]]
        e["direct_status"] = "host_observed" if sample.calls else "unobserved"
        key = e["mode"],e["width"]
        if key in self.captures:
            e["capture_ref"] = list(key)
            if key not in self.emitted:
                self.emitted.add(key)
                e["capture_phase"] = self.captures[key]
        # Only after the model has returned. Never write per layer or during graph capture.
        if self.stream is None:
            path = Path(os.environ["MOE_EVENT_DIR"])/f"ep-collective-{e['rank']}.jsonl"
            self.stream = path.open("x",encoding="utf8",buffering=1)
        self.stream.write(json.dumps(e,separators=(",",":"))+"\n")


taps = Observer()


def install(patches):
    required = {"MOE_LAYOUT":"ep6","B1_PREFILL_MODE":"probe","B1_P_PADDING":"1",
                "B1_P_COLLECTIVES":"1"}
    if any(os.getenv(k)!=v for k,v in required.items()):
        raise ValueError("EP collective evidence requires an isolated EP6 Pprobe with DP logging")
    runner,graphs = GPU+"model_runner",GPU+"cudagraph_utils"
    if any(k in sys.modules for k in (runner,graphs,COMM)):
        raise RuntimeError("install collective observations before importing vLLM")
    if not any("prefill.dp_padding import after" in code for _,code in patches.get(runner,[])):
        raise ValueError("install the DP observer first")
    if any("_b1_ep" in code for _,code in patches.get(COMM,[])):
        raise ValueError("duplicate EP observer")
    def add(module,marker,code):
        patches.setdefault(module,[]).append((marker,code))
    module_import = "from prefill.ep_collective_diag import taps as _b1_ep\n"
    add(runner,"        # Run model.\n        if batch_desc.cg_mode == CUDAGraphMode.FULL:",
        "        "+module_import+
        "        from prefill.dp_padding import _journal as _b1_dp\n"
        "        _b1_ep.begin_step(_b1_dp, self.dp_rank, batch_desc, is_profile)\n")
    add(runner,"        self.kv_connector.finish_forward()",
        "        _b1_ep.end_step()\n")
    add(graphs,"                    # Prepare inputs and get forward function",
        "                    "+module_import+"                    _b1_ep.end_capture()\n")
    add(graphs,"                    # Capture\n                    logger.debug(",
        "                    _b1_ep.begin_capture(self, desc)\n")
    add(graphs,"        self._graphs_captured = True\n\n    def captured_token_counts",
        "        "+module_import+"        _b1_ep.end_capture()\n")
    add(COMM,"class CudaCommunicator(DeviceCommunicatorBase):",module_import+"\n")

    def call(marker,body):
        indent = marker[:len(marker)-len(marker.lstrip())]
        # torch.compiler.is_compiling is a host-side check. Never trace logging into graphs.
        add(COMM,marker,indent+"if not torch.compiler.is_compiling() and _b1_ep.active is not None:\n"
                        +indent+"    "+body+"\n")
    call('        if dim != 0:\n            raise NotImplementedError("only dim 0 all-gatherv is supported")',
         '_b1_ep.active.observe("ag",self,input_,dim,sizes)')
    call('        sizes_are_explicit = sizes is not None',
         '_b1_ep.active.observe("rs",self,input_,dim,sizes)')
    # Direct branch observations. Count actual host calls per list component.
    for marker,label in (
        ("                pynccl_comm.all_gatherv(output_tensor, input_, sizes=sizes)","agv"),
        ("                pynccl_comm.all_gather(output_tensor, input_)","ag"),
        ("                pynccl_comm.reduce_scatterv(output, input_tensor, sizes=sizes)","rsv"),
        ("                pynccl_comm.reduce_scatter(output, input_tensor)","rs"),
        ("                pynccl_comm.reduce(reduced, input_tensor, root=0)","rs_deterministic"),
        ("            pynccl_comm.all_gather(symm_out, inp)","ag_symm"),
        ("        pynccl_comm.all_gather(symm_output, input_)","ag_symm"),
        ("        pynccl_comm.reduce_scatter(output, symm_input)","rs_symm")):
        call(marker,f'if self.world_size==6: _b1_ep.active.paths["{label}"] += 1')
