"""vLLM 0.34.0 adapter. Only marlin_moe.ops is redirected, never torch.ops."""

import atexit
import ctypes as C
import hashlib
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace

from . import event

HERE = Path(__file__).resolve().parent
ROWS = (1, 2, 4, 6, 8, 12, 16, 18, 19, 20, 21, 22, 24, 30, 32, 36, 40, 42,
        48, 54, 56, 60, 64)
LAYOUTS = {"pp2": (128,), "ep6": (21, 22)}
PIN = "0.34.0"
ABI = ("input output b_qweight b_bias b_scales global_scale b_qzeros workspace "
       "sorted_token_ids expert_ids num_tokens_past_padded topk_weights "
       "moe_block_size top_k mul_topk_weights b_q_type size_m size_n size_k "
       "use_atomic_add use_fp32_reduce is_zp_float thread_k thread_n blocks_per_sm")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def library_path():
    return Path(os.getenv("B1_K_LIB", HERE / "libb1k.so")).resolve()


def fingerprint(mm, torch):
    return dict(vllm=version("vllm"), torch=str(torch.__version__),
                cuda=torch.version.cuda, sm=89, library=digest(library_path()),
                marlin=digest(mm.__file__), ops=digest(mm.ops.__file__),
                files={name: digest(HERE / name) for name in
                       ("__init__.py", "runtime.py", "down.cu", "bench.py")})


def check_proof(proof, expected):
    if (expected.get("vllm") != PIN or proof.get("fingerprint") != expected
            or proof.get("passed") is not True or proof.get("graph") is not True
            or proof.get("compiled") is not True
            or proof.get("experts") != [21, 22, 128]
            or proof.get("rows") != list(ROWS)):
        raise ValueError("unverified binary, environment or test coverage")


def allowed_rows():
    value = os.getenv("B1_K_ROWS")
    selected = set(map(int, value.split(","))) if value is not None else set(ROWS)
    if not selected or not selected.issubset(ROWS):
        raise ValueError("unsupported B1_K_ROWS")
    return selected


class Native:
    def __init__(self):
        self.lib = C.CDLL(str(library_path()))
        self.launch = self.lib.b1k_launch
        self.launch.argtypes = [C.c_void_p] * 8 + [C.c_int] * 4 + [C.c_void_p]
        self.launch.restype = C.c_int
        self.lib.b1k_read.argtypes = [C.POINTER(C.c_ulonglong)]
        self.lib.b1k_read.restype = C.c_int

    def counts(self):
        buf = (C.c_ulonglong * 65)()
        code = self.lib.b1k_read(buf)
        if code:
            raise RuntimeError(f"b1k_read CUDA error {code}")
        return {i: int(n) for i, n in enumerate(buf) if n}

    def run(self, pointers, routes, e, blocks, count, stream):
        code = self.launch(*pointers, routes, e, blocks, int(count), stream)
        if code:
            # Reissuing work after a launch error may corrupt the active graph.
            event("error", "launch", routes // 8, code=code)
            raise RuntimeError(f"b1k_launch CUDA error {code}")


def reject(torch, tensors, layout, rows):
    x, out, w, s, ids, experts, padded, router = tensors
    m = x.shape[0] if x.ndim == 2 else 0
    e = w.shape[0] if w.ndim == 3 else 0
    if m % 8 or m // 8 not in rows:
        return "rows"
    # The standalone bench exercises all three expert counts in one process.
    if e not in ((21, 22, 128) if layout is None else LAYOUTS[layout]):
        return "experts"
    cap = min(m * 8, m + 128 * 7)
    shapes = ((m, 768), (m, 2048), (e, 48, 4096), (e, 6, 2048),
              (cap,), (cap // 8,), (1,), (m // 8, 8))
    dtypes = (torch.bfloat16, torch.bfloat16, torch.int32, torch.bfloat16,
              torch.int32, torch.int32, torch.int32, torch.float32)
    for t, shape, dtype in zip(tensors, shapes, dtypes):
        if tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous():
            return "format"
        if not t.is_cuda or t.device != x.device:
            return "device"
    if torch.cuda.current_device() != x.device.index:
        return "device"
    if torch.cuda.get_device_capability(x.device) != (8, 9):
        return "architecture"
    return ""


def pointer_error(tensors, pointers):
    if any(p == 0 or p % a for p, a in zip(pointers, (4, 2, 16, 16, 4, 4, 4, 4))):
        return "alignment"
    start, end = pointers[1], pointers[1] + tensors[1].nbytes
    if any(i != 1 and p < end and p + t.nbytes > start
           for i, (p, t) in enumerate(zip(pointers, tensors))):
        return "overlap"
    return ""


def bind(mm, torch, native, layout, rows, count, *, diagnostic=True):
    """Register an opaque out-variant so graph tracing never sees data_ptr()."""
    original = mm.ops.moe_wna16_marlin_gemm
    if list(inspect.signature(original).parameters) != ABI.split():
        raise ValueError("vLLM Marlin ABI mismatch")
    uint4 = mm.scalar_types.uint4b8
    lib = torch.library.Library("b1k", "FRAGMENT")
    lib.define("down_(Tensor x, Tensor(a!) out, Tensor w, Tensor s, "
               "Tensor(b!) locks, Tensor ids, Tensor experts, Tensor padded, "
               "Tensor router) -> ()")

    def dispatch(x, out, w, s, locks, ids, experts, padded, router):
        tensors = x, out, w, s, ids, experts, padded, router
        reason = reject(torch, tensors, layout, rows)
        if not reason:
            ptr = [t.data_ptr() for t in tensors]
            reason = pointer_error(tensors, ptr)
        m = x.shape[0]
        if reason:
            if diagnostic:
                event("fallback", reason, m // 8, torch.cuda.is_current_stream_capturing())
            original(x, out, w, None, s, None, None, locks, ids, experts, padded,
                     router, 8, 1, True, uint4, m, 2048, 768, False, True, False)
            return
        native.run(ptr, m, w.shape[0], experts.numel(), count,
                   torch.cuda.current_stream().cuda_stream)
        if diagnostic:
            event("hit", "w2", m // 8, torch.cuda.is_current_stream_capturing(),
                  experts=w.shape[0], device=x.device.index)

    lib.impl("down_", dispatch, "CUDA")
    lib.impl("down_", lambda *args: None, "Meta")

    def gemm(input, output, b_qweight, b_bias, b_scales, global_scale, b_qzeros,
             workspace, sorted_token_ids, expert_ids, num_tokens_past_padded,
             topk_weights, moe_block_size, top_k, mul_topk_weights, b_q_type,
             size_m, size_n, size_k, use_atomic_add, use_fp32_reduce, is_zp_float,
             thread_k=-1, thread_n=-1, blocks_per_sm=-1):
        if (top_k == 1 and size_n == 2048 and size_k == 768 and moe_block_size == 8
                and b_q_type.id == uint4.id and mul_topk_weights and not use_atomic_add
                and use_fp32_reduce and not is_zp_float and b_bias is None
                and global_scale is None and b_qzeros is None and output is not None
                and thread_k == thread_n == blocks_per_sm == -1 and input.is_cuda
                and size_m == input.size(0)):
            torch.ops.b1k.down_(input, output, b_qweight, b_scales, workspace,
                                sorted_token_ids, expert_ids, num_tokens_past_padded,
                                topk_weights)
            return output
        if diagnostic and top_k == 1 and not torch.compiler.is_compiling():
            event("fallback", "unsupported_gemm", size_m // 8,
                  torch.cuda.is_current_stream_capturing() if input.is_cuda else False)
        return original(input, output, b_qweight, b_bias, b_scales, global_scale,
                        b_qzeros, workspace, sorted_token_ids, expert_ids,
                        num_tokens_past_padded, topk_weights, moe_block_size, top_k,
                        mul_topk_weights, b_q_type, size_m, size_n, size_k,
                        use_atomic_add, use_fp32_reduce, is_zp_float,
                        thread_k, thread_n, blocks_per_sm)

    # Keep the torch.library object alive for the lifetime of the function.
    gemm._library = lib
    return gemm


def attach(mm):
    import torch
    layout = os.environ["MOE_LAYOUT"]
    mode = os.environ["B1_K"]
    if version("vllm") != PIN:
        raise ValueError(f"requires vLLM {PIN}")
    if mode == "sample":
        from .sample import sampler
        mm.fused_marlin_moe = sampler(mm, torch, layout)
    else:
        proof = json.loads(Path(os.getenv("B1_K_PROOF", HERE / "proof.json")).read_text())
        expected = fingerprint(mm, torch)
        check_proof(proof, expected)
        rows = allowed_rows()
        count = os.getenv("B1_K_COUNT", "0") == "1"
        native = Native()
        ops = SimpleNamespace(**vars(mm.ops))
        ops.moe_wna16_marlin_gemm = bind(mm, torch, native, layout, rows, count)
        if count:
            def report():
                if torch.cuda.is_initialized():
                    try:
                        event("device_counts", counts=native.counts())
                    except RuntimeError as exc:
                        event("error", "counts_unavailable", detail=str(exc))
            atexit.register(report)
        mm.ops = ops
    mm._b1k_installed = True
    event("installed", mode, **({"rows_enabled": sorted(rows),
                                  "library": expected["library"], "count": count}
                                 if mode == "on" else {}))
