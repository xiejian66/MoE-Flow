"""Replay recorded inputs through the installed vLLM PP tensor-dict path on two GPUs."""
import argparse
from collections import defaultdict
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors

from check_boundary import reference
from moe_pp_worker import BoundaryWorker
from pp_codec import MODES, row_maps, row_runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--sequence", type=Path, nargs="*", default=None, metavar="ACTIVATION_PT",
                        help="check alternating shapes; use recorded activations or an empty value for fixtures")
    args = parser.parse_args()
    if min(args.rounds, args.steps) < 1:
        parser.error("round and step counts must be positive")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=90))
    assert dist.get_world_size() == 2
    pp = GroupCoordinator([[0, 1]], rank, "nccl", False, group_name="pp_wire_probe")
    tp = GroupCoordinator([[0], [1]], rank, "nccl", False, group_name="tp_wire_probe")
    torch.manual_seed(723)
    if args.sample:
        sample = torch.load(args.sample, weights_only=True, map_location="cpu")
        h, r = sample["hidden"].to(device), sample["residual"].to(device)
    else:
        h = torch.randn((128,2048), dtype=torch.bfloat16, device=device)
        r = torch.randn_like(h)
        sample = dict(request_ids=["a", "b", "c", "d"], scheduled_rows=[1,95,16,16],
                      prefill_len=[4,96,32,16], prefill_done=[4,1,32,0],
                      query_offsets=[0,1,96,112,128], logical_rows=128)
    dist.broadcast(h, 0)
    dist.broadcast(r, 0)
    n = h.shape[0]
    batch = SimpleNamespace(req_ids=sample["request_ids"], num_reqs=len(sample["request_ids"]),
                            num_scheduled_tokens=np.asarray(sample["scheduled_rows"]),
                            query_start_loc_np=np.asarray(sample["query_offsets"]),
                            prefill_len_np=np.asarray(sample["prefill_len"]),
                            num_computed_prefill_tokens_np=np.asarray(sample["prefill_done"]),
                            num_tokens=sample["logical_rows"], num_tokens_after_padding=n,
                            num_draft_tokens=0, pcp=None, num_admitted_draft_tokens=None)
    runs = row_runs(batch, n)
    worker = SimpleNamespace(model_runner=SimpleNamespace(execute_model_state=SimpleNamespace(input_batch=batch)))
    original = (pp.isend_tensor_dict, pp.irecv_tensor_dict)
    methods = {}
    for mode in MODES:
        os.environ["MOE_PP_MODE"] = mode
        pp.isend_tensor_dict, pp.irecv_tensor_dict = original
        BoundaryWorker.install_pp_codec(worker, pp, tp)
        methods[mode] = (pp.isend_tensor_dict, pp.irecv_tensor_dict)
    previous = []
    dst_h, dst_r = torch.empty_like(h), torch.empty_like(r)

    def step(mode):
        nonlocal previous
        send, recv = methods[mode]
        if rank == 0:
            for handle in previous:
                handle.wait()
            handles = send(dict(hidden_states=h, residual=r), all_gather_group=tp)
            previous = handles[1:]
        else:
            tensors, handles, callbacks = recv(all_gather_group=tp)
            ready = AsyncIntermediateTensors(tensors, handles, callbacks)
            # The runner copies both received intermediates into its input buffers.
            dst_h.copy_(ready.tensors["hidden_states"])
            dst_r.copy_(ready.tensors["residual"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        for _ in range(3):
            step(mode)
        if rank == 1:
            flags = [f for size,f in runs for _ in range(size)] if mode == "C1" else [mode in ("C2","C3")] * n
            _, ref = reference(h, r, flags)
            assert torch.equal(dst_h, ref) and torch.equal(dst_r.view(torch.uint8), r.view(torch.uint8)), mode
    windows = defaultdict(list)
    cold = {}
    backend = os.environ.get("MOE_PP_BACKEND", "segments")
    if backend == "bitmap":
        for mode in MODES[1:]:
            row_maps.cache_clear()
            dist.barrier(device_ids=[rank])
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            step(mode)
            for handle in previous:
                handle.wait()
            previous = []
            torch.cuda.synchronize()
            slower = torch.tensor((time.perf_counter_ns()-start)/1e6,device=device)
            dist.all_reduce(slower,op=dist.ReduceOp.MAX)
            cold[mode] = slower.item()
        for mode in MODES:
            step(mode)
    for i in range(args.rounds):
        pivot = i % len(MODES)
        for mode in MODES[pivot:] + MODES[:pivot]:
            dist.barrier(device_ids=[rank])
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            for _ in range(args.steps):
                step(mode)
            for handle in previous:
                handle.wait()
            previous = []
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - start) / (1e6 * args.steps)
            slower = torch.tensor(elapsed, device=device)
            dist.all_reduce(slower, op=dist.ReduceOp.MAX)
            windows[mode].append(slower.item())
    if rank == 0:
        report = dict(source="vllm GroupCoordinator with CPU metadata and lazy receiver",
                      sample=str(args.sample) if args.sample else "synthetic-interleaved",
                      rows=n, runs=runs, steps=args.steps, rounds=args.rounds,
                      windows_ms=windows, median_ms={m:statistics.median(v) for m,v in windows.items()},
                      uuid_order=os.environ["CUDA_VISIBLE_DEVICES"], seed=723,
                      backend=backend, cold_map_single_step_ms=cold)
        if args.sample:
            with args.sample.open("rb") as f:
                report["sample_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        with (args.out_dir / "replay.json").open("x") as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report), flush=True)
    dist.barrier()
    if args.profile:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as profile:
            # Kineto initialization differs across ranks. Align the start of
            # diagnostic traffic through Gloo without injecting a GPU collective.
            dist.barrier(group=pp.cpu_group)
            for mode in MODES:
                with torch.profiler.record_function(f"pp_group_{mode}"):
                    step(mode)
            torch.cuda.synchronize()
        profile.export_chrome_trace(str(args.out_dir / f"rank{rank}.pt.trace.json"))
    if args.sequence is not None:
        from sequence_replay import check
        result = check(worker, methods, tp, rank, args.sequence)
        if rank == 0:
            with (args.out_dir / "sequence.json").open("x") as f:
                json.dump(result, f, indent=2)
    dist.barrier()
    pp.destroy()
    tp.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
