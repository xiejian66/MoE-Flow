"""Opt-in single-request PP router diagnostic, bound only when that request arrives."""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from moe_pp_worker import BoundaryWorker
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import bind_routed_experts_capturer


class RouteProbeWorker(BoundaryWorker):
    def execute_model(self, scheduler_output, *args, **kwargs):
        target=os.environ["MOE_PP_ROUTE_REQUEST"]
        scheduled=scheduler_output.num_scheduled_tokens if scheduler_output is not None else {}
        external="chatcmpl-"+target
        matches=[rid for rid in scheduled if rid==external or rid.startswith(external+"-")]
        if not matches:
            return super().execute_model(scheduler_output,*args,**kwargs)
        if len(scheduled)!=1:
            raise RuntimeError("router probe requires its own isolated request")
        rid=matches[0]
        if not hasattr(self,"route_sink"):
            self.route_sink=SingleRequestRoutes()
            bind_routed_experts_capturer(self.model_runner.model,self.route_sink)
        current={r.req_id:r.num_computed_tokens for r in scheduler_output.scheduled_new_reqs}
        cached=scheduler_output.scheduled_cached_reqs
        current.update(zip(cached.req_ids,cached.num_computed_tokens))
        self.route_sink.begin(scheduled[rid])
        result=super().execute_model(scheduler_output,*args,**kwargs)
        self.route_sink.finish(rid,current[rid])
        return result


class SingleRequestRoutes:
    def __init__(self):
        self.directory=Path(os.environ["MOE_EVENT_DIR"])/"pp-routes"
        self.directory.mkdir(exist_ok=True)
        self.stage=get_pp_group().rank_in_group
        self.restore_rows=None
        self.snapshots=None

    def begin(self,rows):
        self.rows=rows
        self.snapshots={}
        self.duplicates=set()
        self.start_us=time.monotonic_ns()//1000

    def capture(self,layer_id,topk_ids):
        if self.snapshots is None:
            return
        if layer_id in self.snapshots:
            self.duplicates.add(layer_id)
        # The native callback receives logical top-k IDs, before physical EP remapping.
        # Clone on device here because the runner can reuse the routing work buffer.
        self.snapshots[layer_id]=topk_ids[:self.rows].detach().to(torch.int16).clone()

    def finish(self,rid,offset):
        captured=self.snapshots
        self.snapshots=None
        layers=sorted(captured)
        record={"internal_id":rid,"offset":int(offset),"rows":int(self.rows),"stage":self.stage,
                "layer_ids":layers,"duplicate_layers":sorted(self.duplicates),
                "custom_row_restorer":self.restore_rows is not None,"host_begin_us":self.start_us,
                "source":"vllm bind_routed_experts_capturer per-layer callback"}
        if layers:
            data=torch.stack([captured[l] for l in layers],dim=1).cpu().numpy()
            path=self.directory/f"stage-{self.stage}-offset-{offset}.npy"
            with path.open("xb") as fp:
                np.save(fp,data,allow_pickle=False)
            record.update(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          shape=list(data.shape),unique_top8=bool(np.all(np.diff(np.sort(data,axis=-1),axis=-1)!=0)),
                          minimum=int(data.min()),maximum=int(data.max()))
        record["host_end_us"]=time.monotonic_ns()//1000
        with (self.directory/f"stage-{self.stage}.jsonl").open("a") as fp:
            print(json.dumps(record),file=fp)
