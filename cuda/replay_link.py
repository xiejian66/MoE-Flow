"""Measure native and C0-C3 over the PP link with identical row order on each rank."""
import argparse
import hashlib
import json
import os
import statistics
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from check_boundary import reference
from pp_codec import Codec, MODES, WIDTH, packet_layout, wire_bytes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=Path, help="real sender sample written by MOE_PP_SAMPLE_DIR")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1 or args.steps < 1:
        parser.error("rounds and steps must be positive")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=90))
    assert dist.get_world_size() == 2
    torch.manual_seed(723)
    codec = Codec()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.sample:
        saved = torch.load(args.sample, weights_only=True, map_location="cpu")
        h, r = saved["hidden"].to(device), saved["residual"].to(device)
        runs = saved["runs"]
    else:
        runs = [(1, False), (95, True), (16, False), (16, True)]
        h = torch.randn((128, WIDTH), device=device, dtype=torch.bfloat16)
        r = torch.randn_like(h)
    # Both sides verify against the exact sender inputs even for random probes.
    dist.broadcast(h, 0)
    dist.broadcast(r, 0)
    rows = h.shape[0]
    out, residual = torch.empty_like(h), torch.empty_like(r)
    layouts = {mode: packet_layout(mode, rows, runs) for mode in MODES[1:]}
    wires = {mode: torch.empty(wire_bytes(layout), device=device, dtype=torch.uint8)
             for mode, layout in layouts.items()}
    transfer = dist.isend if rank == 0 else dist.irecv
    native = [dist.P2POp(transfer, t, 1 - rank) for t in ((h, r) if rank == 0 else (out, residual))]

    def step(mode):
        if mode == "native":
            for work in dist.batch_isend_irecv(native):
                work.wait()
        else:
            wire, segments = wires[mode], layouts[mode]
            if rank == 0:
                codec.launch(h, r, wire, segments, split=mode == "C2")
            transfer(wire, 1 - rank).wait()
            if rank == 1:
                codec.launch(out, residual, wire, segments, unpack=True)

    for mode in MODES:
        for _ in range(3):
            step(mode)
        if rank == 1:
            flags = [flag for n, flag in runs for _ in range(n)] if mode == "C1" else [mode in ("C2", "C3")] * rows
            expected_wire, expected_h = reference(h, r, flags)
            assert torch.equal(expected_h, out) and torch.equal(r.view(torch.uint8), residual.view(torch.uint8))
            if mode != "native":
                assert torch.equal(expected_wire, wires[mode])
    observations = {m: [] for m in MODES}
    for i in range(args.rounds):
        pivot = i % len(MODES)
        for mode in MODES[pivot:] + MODES[:pivot]:
            dist.barrier(device_ids=[rank])
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(args.steps):
                step(mode)
            end.record()
            end.synchronize()
            ms = torch.tensor(begin.elapsed_time(end) / args.steps, device=device)
            dist.all_reduce(ms, op=dist.ReduceOp.MAX)
            observations[mode].append(float(ms.item()))
    # Instrumented passes follow the timed passes. Each duration uses one
    # rank's stream; sender and receiver intervals may overlap and cannot add.
    phases = {}
    for mode in MODES:
        per_stage = []
        for _ in range(5):
            dist.barrier(device_ids=[rank])
            start, packed, transferred, end = (torch.cuda.Event(enable_timing=True) for _ in range(4))
            start.record()
            if mode != "native" and rank == 0:
                codec.launch(h, r, wires[mode], layouts[mode], split=mode == "C2")
            packed.record()
            if mode == "native":
                for work in dist.batch_isend_irecv(native):
                    work.wait()
            else:
                transfer(wires[mode], 1 - rank).wait()
            transferred.record()
            if mode != "native" and rank == 1:
                codec.launch(out, residual, wires[mode], layouts[mode], unpack=True)
            end.record()
            end.synchronize()
            per_stage.append(dict(pack_ms=start.elapsed_time(packed),
                                  submit_and_wait_ms=packed.elapsed_time(transferred),
                                  unpack_ms=transferred.elapsed_time(end)))
        phases[mode] = per_stage
    with (args.out_dir / f"phases-rank{rank}.json").open("x") as f:
        json.dump(phases, f, indent=2)
    if rank == 0:
        result = dict(sample=str(args.sample) if args.sample else "synthetic-interleaved", rows=rows,
                      runs=runs, uuid_order=os.getenv("CUDA_VISIBLE_DEVICES"), torch=torch.__version__,
                      nccl=torch.cuda.nccl.version(), steps=args.steps, rounds=args.rounds,
                      payload_bytes={"native": rows * 8192, **{m: w.numel() for m, w in wires.items()}},
                      windows_ms=observations, median_ms={m: statistics.median(v) for m, v in observations.items()},
                      seed=723, checked_per_mode=True, backend=codec.backend)
        if args.sample:
            with args.sample.open("rb") as stream:
                result["sample_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        with (args.out_dir / "replay.json").open("x") as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
