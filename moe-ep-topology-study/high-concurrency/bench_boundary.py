"""Time native CUDA C++ encoders across physical GPU 2 -> 1 using NCCL."""
import ctypes
import json
import os
import statistics
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist


def bind_cuda():
    lib = ctypes.CDLL(str(Path(__file__).with_name("libboundary.so").resolve()))
    ptr, num = ctypes.c_void_p, ctypes.c_int
    lib.pack_boundary.argtypes = [ptr, ptr, ptr, num, num, num, ptr]
    lib.unpack_boundary.argtypes = [ptr, ptr, ptr, num, num, ptr]
    lib.pack_boundary.restype = lib.unpack_boundary.restype = num
    return lib


def reference(x, n_raw):
    out = x.clone()
    if n_raw < x.shape[0]:
        tail = x[n_raw:].float().reshape(-1, 16, 128)
        scale = (tail.abs().amax(dim=-1, keepdim=True) / 127).bfloat16().float()
        scale = torch.where(scale == 0, 1.0, scale)
        q = (tail / scale).round().clamp(-127, 127)
        out[n_raw:] = (q * scale).reshape(-1, 2048).bfloat16()
    return out


def run_case(lib, rank, rows, decode_rows):
    device = torch.device("cuda", rank)
    x = torch.randn(rows, 2048, device=device, dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    x[:, :128] = 0
    x[:, 128] = 31
    x[:, 256:384] *= 1e-20
    for tensor in (x, residual):
        dist.broadcast(tensor, src=0)
    out, rout = torch.empty_like(x), torch.empty_like(x)
    stream = torch.cuda.current_stream().cuda_stream
    sender = rank == 0
    peer = 1-rank
    send_or_recv = dist.isend if sender else dist.irecv
    native_ops = [dist.P2POp(send_or_recv, t, peer) for t in ((x, residual) if sender else (out, rout))]
    formats = {"raw_pack": rows, "split_all": 0, "fused_all": 0}
    if 0 < decode_rows < rows:
        formats["fused_prefill_only"] = decode_rows
    wires = {n: torch.empty(8192*n + 6176*(rows-n), device=device, dtype=torch.uint8)
             for n in set(formats.values())}

    def step(method):
        if method == "native_bf16":
            for work in dist.batch_isend_irecv(native_ops):
                work.wait()
            return
        n_raw = formats[method]
        wire = wires[n_raw]
        if sender:
            error = lib.pack_boundary(x.data_ptr(), residual.data_ptr(), wire.data_ptr(), rows,
                                      n_raw, int(method=="split_all"), stream)
            if error: raise RuntimeError(f"pack launch {error}")
        send_or_recv(wire, peer).wait()
        if not sender:
            error = lib.unpack_boundary(wire.data_ptr(), out.data_ptr(), rout.data_ptr(),
                                        rows, n_raw, stream)
            if error: raise RuntimeError(f"unpack launch {error}")

    methods = ["native_bf16", *formats]
    saved_split_packet = None
    for method in methods:
        for _ in range(4):
            step(method)
        if sender and method == "split_all":
            saved_split_packet = wires[0].clone()
        if sender and method == "fused_all":
            assert torch.equal(wires[0], saved_split_packet), "packet mismatch"
        if not sender:
            expected = reference(x, formats.get(method, rows))
            assert torch.equal(out, expected) and torch.equal(rout, residual), method
    samples = {m:[] for m in methods}
    for i in range(2*len(methods)):
        order = i % len(methods)
        for method in methods[order:] + methods[:order]:
            dist.barrier(device_ids=[rank])
            b,e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            b.record()
            for _ in range(12): step(method)
            e.record()
            e.synchronize()
            value = torch.tensor(b.elapsed_time(e)/12,device=device)
            dist.all_reduce(value,op=dist.ReduceOp.MAX)
            samples[method].append(round(value.item(),5))
    if sender:
        print("CUDA_BOUNDARY", json.dumps({"rows": rows,"decode_rows": decode_rows,
              "median_ms": {m: round(statistics.median(v),5) for m,v in samples.items()},
              "windows_ms":samples}), flush=True)


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2,1":
        raise RuntimeError("This physical-link benchmark expects CUDA_VISIBLE_DEVICES=2,1.")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.manual_seed(8800+rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda",rank), timeout=timedelta(seconds=90))
    lib = bind_cuda()
    for rows, decode_rows in [(1,1),(16,16),(64,64),(128,128),(256,256),(256,192),(256,4)]:
        run_case(lib, rank, rows, decode_rows)
    dist.destroy_process_group()
