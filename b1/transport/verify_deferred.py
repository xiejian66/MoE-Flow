"""2-process transport check. CPU uses only hash-pinned vLLM transport methods."""
import argparse
import ast
from collections import deque, namedtuple
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import pickle
from types import SimpleNamespace
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist

from .metrics import Metrics
from .protocol import KEYS, WIDTH
from .runtime import Edge
from .deferred import DeferredEdge, WIRE, compatible

# The CPU path runs the exact native dict methods without importing CUDA vLLM.
SOURCE_SHA256 = "a094031541d0d108cc35f5748ed5e079008198d63a2ae58001a60c31f8c5b123"
TensorMetadata = namedtuple("TensorMetadata", ["device", "dtype", "size"])
WORKER_SHA256 = "f165f890363726a8b1c4b1baed44fd01639894d3266571517aea1dca475cccea"


def load_cpu_consumer(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != WORKER_SHA256:
        raise ValueError("expected archived 0.34.0 gpu_worker.py")
    module = ast.parse(raw)
    module.body = [n for n in module.body if getattr(n, "name", None) == "AsyncIntermediateTensors"]
    class Base:
        def __init__(self, tensors):
            self.tensors = tensors
    scope = dict(IntermediateTensors=Base)
    import __future__
    exec(compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag), scope)
    return scope["AsyncIntermediateTensors"]


def load_cpu_methods(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("expected archived 0.34.0 parallel_state.py")
    module = ast.parse(raw)
    selected = []
    for node in module.body:
        if getattr(node, "name", None) in ("_RetainedHandle", "_split_tensor_dict"):
            selected.append(node)
        if isinstance(node, ast.ClassDef) and node.name == "GroupCoordinator":
            methods = {"_should_use_all_gather", "_reap_completed_isends", "isend_object",
                       "recv_object", "isend_tensor_dict", "irecv_tensor_dict",
                       "first_rank", "is_first_rank"}
            node.body = [fn for fn in node.body if getattr(fn, "name", None) in methods]
            selected.append(node)
    module.body = selected
    scope = dict(torch=torch, pickle=pickle, deque=deque, TensorMetadata=TensorMetadata)
    import __future__
    exec(compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag), scope)
    return scope["GroupCoordinator"], scope["_RetainedHandle"]


class Runner:
    pp_handler = None
    max_num_tokens = 256

    def __init__(self, device):
        self.device = device
        self.execute_model_state = SimpleNamespace(input_batch=None)

    def prepare_inputs(self):
        return self.execute_model_state.input_batch

    def execute_model(self, carrier):
        self.prepare_inputs()
        if self.turn % 13 == 0:
            time.sleep(.001)
        tensors = carrier.tensors
        assert tensors is carrier.tensors
        # vLLM copies both inputs into stable graph buffers at first consumption.
        return {key: value.clone() for key, value in tensors.items()}


def example(step, device):
    live, rows, prefill = [(19, 24, False), (20, 24, False), (21, 24, False),
                           (22, 24, False), (24, 24, False), (127, 128, True),
                           (1, 1, False), (17, 24, False)][(step - 1) % 8]
    counts = [live] if prefill else [1] * live
    if step % 10 in (3, 7):
        live, rows, prefill = (150, 152, True) if step % 10 == 3 else (154, 160, True)
        counts = [1]*(live-128)+[128]
    batch = SimpleNamespace(
        num_reqs=len(counts), req_ids=[f"request-{i}" for i in range(len(counts))],
        num_tokens=live, num_tokens_after_padding=rows, has_prefill=prefill,
        num_draft_tokens=0, num_scheduled_tokens=np.array(counts),
        query_start_loc_np=np.cumsum([0] + counts))
    # Carry all 2^16 bit patterns, including signed zero, NaNs and infinities.
    base = torch.arange(rows * WIDTH, dtype=torch.int32, device=device).reshape(rows, WIDTH)
    tensors = {k: (base + step * 997 + i).to(torch.int16).view(torch.bfloat16)
               for i, k in enumerate(KEYS)}
    if step % 11 == 0:
        tensors["extra"] = tensors["residual"][:1].clone()
    return batch, tensors


def vary_fallback(step, batch, tensors, sender_patched):
    """Vary the same every-eleventh-step fallback, keeping the hit count fixed."""
    if step % 11:
        return
    case = (step // 11) % 7
    if case == 0 or (case == 6 and not sender_patched):
        # Native vLLM 0.34.0 has no device completion gate for empty sends.
        return
    del tensors["extra"]
    if case == 1:
        tensors["hidden_states"] = tensors["hidden_states"][:, :WIDTH//2].contiguous()
    elif case == 2:
        tensors["residual"] = tensors["residual"].view(torch.float16)
    elif case == 3:
        h = tensors["hidden_states"]
        # Native TP1 reshape flattens this transpose into a contiguous copy.
        if h.shape[0] == 1:
            h = h.repeat(2, 1)
        tensors["hidden_states"] = h.t().contiguous().t()
    elif case == 4:
        batch.num_tokens_after_padding += 1
    elif case == 5:
        batch.num_tokens_after_padding = Runner.max_num_tokens + 1
        for k in KEYS:
            tensors[k] = tensors[k][:1].repeat(batch.num_tokens_after_padding, 1)
    elif case == 6:
        for k in KEYS:
            tensors[k] = tensors[k][:0]


def exercise(rank, cpu_group, device_group, device, methods, modes, turns, directory,
             varied=False):
    cls, retained, carrier_cls = methods
    if not compatible(carrier_cls):
        raise RuntimeError("unsupported AsyncIntermediateTensors contract")
    group = cls.__new__(cls)
    group.ranks, group.world_size = [0, 1], 2
    group.rank = group.rank_in_group = rank
    group.cpu_group, group.device_group = cpu_group, device_group
    group.use_cpu_custom_send_recv = False
    group._pending_isends = deque()
    runner = Runner(device)
    mode = modes[rank]
    metrics = Metrics(rank, mode, directory)
    if mode != "off":
        factory = DeferredEdge if mode in WIRE else Edge
        edge = factory(group, runner, mode, metrics, dist.distributed_c10d._get_default_store(),
                    retained)
        edge.install()
    tp = SimpleNamespace(world_size=1, rank_in_group=0, all_gather=lambda x, **kw: x)
    expected_active = modes[0] == modes[1] and mode != "off"
    pending = []
    checks = []
    misses = 0
    for step in range(1, turns + 1):
        for work in pending:
            work.wait()
        batch, tensors = example(step, device)
        if varied:
            vary_fallback(step, batch, tensors, modes[0] != "off")
            if step % 11 == 1 and step > 3:
                tensors["extra"] = tensors["residual"][:1].clone()
        fallback = step % 11 == 0 or (varied and step % 11 == 1 and step > 3)
        misses += int(fallback)
        runner.turn = step
        runner.execute_model_state.input_batch = batch
        if rank == 0:
            if step % 17 == 0:
                time.sleep(.001)
            handles = group.isend_tensor_dict(tensors, all_gather_group=tp)
            pending = handles[1:]
            if expected_active and step > 3 and not fallback:
                if len(handles) != 3 or len(handles[0]._retained) != 1:
                    raise AssertionError("lost device work or did not use a single header")
        else:
            returned, works, post = group.irecv_tensor_dict(all_gather_group=tp)
            if expected_active and mode in WIRE and step > 3:
                if returned or not edge.pending or edge.pending.state != "posted":
                    raise AssertionError("control word was not deferred")
            carrier = carrier_cls(returned, comm_handles=works, comm_postprocess=post)
            result = runner.execute_model(carrier)
            if mode in WIRE and (edge.pending is not None or edge.ring.current is not None):
                raise AssertionError("undrained step")
            if result.keys() != tensors.keys():
                raise AssertionError("native dict fallback failed")
            for key, value in tensors.items():
                if (expected_active and WIRE.get(mode,mode) == "valid" and step > 3 and not fallback
                        and not batch.has_prefill):
                    value[batch.num_tokens:].zero_()
                # Defer scalar reads across multiple slot reuses on CUDA.
                equal = (result[key].view(torch.int16) == value.view(torch.int16)).all()
                checks.append((step, key, equal))
            if step % 32 == 0 or step == turns:
                for checked_step, key, equal in checks:
                    if not bool(equal):
                        raise AssertionError(f"step {checked_step} {key} bit mismatch")
                checks.clear()
    for work in pending:
        work.wait()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dist.barrier(group=cpu_group)
    if rank == 0:
        while group._pending_isends:
            handles, _ = group._pending_isends.popleft()
            handles[0].wait()
    rec = metrics.record
    if rec["active"] != expected_active:
        raise AssertionError(f"unexpected negotiated mode {rec}")
    if expected_active:
        if rec["hits"] != turns - 3 - misses or rec["header_bytes"] != (turns-3)*8:
            raise AssertionError(f"unexpected packet counters {rec}")
        if bool(rec["trimmed_steps"]) != (WIRE.get(mode,mode) == "valid"):
            raise AssertionError("unexpected prefix trimming")
        if mode in WIRE and rank == 1 and rec["deferred_done"] != turns-3:
            raise AssertionError("missing deferred completion")
    elif rec["hits"]:
        raise AssertionError("a peer switched unilaterally")
    metrics.write()
    if rank == 0:
        print(json.dumps(dict(modes=modes, passes=turns, backend=device.type, **rec)),
              flush=True)


def run(rank, args, rendezvous=None):
    torch.set_num_threads(1)
    if args.cpu_source:
        device = torch.device("cpu")
        methods = (*load_cpu_methods(args.cpu_source),
                   load_cpu_consumer(args.cpu_source.parents[1]/"v1/worker/gpu_worker.py"))
    else:
        if int(os.environ["WORLD_SIZE"]) != 2:
            raise ValueError("use torchrun with exactly 2 workers")
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        import vllm
        if vllm.__version__.split("+")[0] != "0.34.0":
            raise ValueError("requires vLLM 0.34.0")
        from vllm.distributed.parallel_state import GroupCoordinator, _RetainedHandle
        from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors
        methods = GroupCoordinator, _RetainedHandle, AsyncIntermediateTensors
    dist.init_process_group("gloo", init_method=rendezvous or "env://", rank=rank,
                            world_size=2, timeout=timedelta(seconds=60))
    try:
        cpu = dist.group.WORLD
        data = dist.new_group([0, 1], backend="gloo" if args.cpu_source else "nccl",
                              timeout=timedelta(seconds=60))
        for modes in (("deferred", "deferred"), ("deferred_valid", "deferred_valid"),
                      ("deferred", "off"), ("off", "deferred_valid"),
                      ("fixed", "deferred"), ("deferred_valid", "valid"),
                      ("deferred", "deferred_valid")):
            exercise(rank, cpu, data, device, methods, modes, args.steps,
                     args.out / "-".join(modes), args.varied)
            dist.barrier()
        dist.destroy_process_group(data)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-source", type=Path, help="pinned vLLM parallel_state.py")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--varied", action="store_true",
                        help="also test shape, dtype, stride, batch and empty fallbacks")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 12:
        parser.error("--steps must be at least 12")
    if args.cpu_source:
        with tempfile.TemporaryDirectory() as tmp:
            rendezvous = "file://" + str((Path(tmp) / "store").absolute())
            torch.multiprocessing.spawn(run, args=(args, rendezvous), nprocs=2)
    else:
        run(int(os.environ["RANK"]), args)


if __name__ == "__main__":
    main()
