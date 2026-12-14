"""GPU-only self-test + paired replay. No CUDA startup without --gpu."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from .runtime import HERE, PIN, ROWS, Native, bind, digest, fingerprint


def require(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def compare(expected, actual):
    if expected.numel() == 0:
        return dict(relative_l2=0.0, max_abs=0.0)
    ref, got = expected.float(), actual.float()
    diff = got - ref
    rel = (diff.norm() / ref.norm().clamp_min(1e-12)).item()
    peak = diff.abs().max().item()
    require(rel <= 0.005 and peak <= 0.02 * ref.abs().max().item() + 1e-4,
            f"numeric mismatch rel_l2={rel}, max_abs={peak}")
    return dict(relative_l2=rel, max_abs=peak)


def weights(e):
    def packed(k, n):
        return torch.randint(-(2**31), 2**31 - 1, (e, k // 16, 2 * n),
                             dtype=torch.int32, device="cuda")

    def scales(k, n):
        return torch.empty(e, k // 128, n, device="cuda", dtype=torch.bfloat16).uniform_(.001, .008)

    return dict(w1=packed(2048, 1536), w2=packed(768, 2048),
                w1_scale=scales(2048, 1536), w2_scale=scales(768, 2048))


def synthetic(w, m, pattern):
    e = len(w["w2"])
    local = None
    if e != 128:
        local = torch.full((128,), -1, device="cuda", dtype=torch.int32)
        local[-e:] = torch.arange(e, device="cuda", dtype=torch.int32)
    logits = torch.randn(m, 128, device="cuda")
    if pattern == "hot":
        logits[:, -8:] += 20
    if pattern == "empty":
        logits[:, :8] += 20
    values, ids = logits.topk(8)
    return dict(**w, hidden_states=torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16),
                topk_ids=ids.int(), topk_weights=values.softmax(1), expert_map=local)


def validate(p, allow_fallback):
    m, e = len(p["hidden_states"]), len(p["w2"])
    require((m in ROWS or (allow_fallback and m == 17)) and e in (21, 22, 128),
            "unsupported sample shape")
    for name, shape, dtype in [
        ("hidden_states", (m, 2048), torch.bfloat16),
        ("w1", (e, 128, 3072), torch.int32), ("w2", (e, 48, 4096), torch.int32),
        ("w1_scale", (e, 16, 1536), torch.bfloat16),
        ("w2_scale", (e, 6, 2048), torch.bfloat16),
        ("topk_weights", (m, 8), torch.float32),
        ("topk_ids", (m, 8), (torch.int32, torch.int64)),
    ]:
        t = p[name]
        types = dtype if isinstance(dtype, tuple) else (dtype,)
        require(t.shape == shape and t.dtype in types and t.is_contiguous(), name)
    ids = p["topk_ids"]
    require(bool(((ids >= 0) & (ids < 128)).all()), "invalid global expert")
    em = p["expert_map"]
    if em is None:
        require(e == 128, "missing EP map")
    else:
        require(em.shape == (128,) and em.dtype == torch.int32 and em.is_contiguous()
                and sorted(em.tolist()) == [-1] * (128 - e) + list(range(e)), "expert_map")


class Case:
    def __init__(self, p, candidate, allow_fallback=False):
        validate(p, allow_fallback)
        self.p, self.candidate = p, candidate
        self.m = len(p["hidden_states"])
        self.e = len(p["w2"])
        self.ids, self.router, self.em = p["topk_ids"], p["topk_weights"], p["expert_map"]
        self.valid = ((self.em[self.ids.long()] >= 0) if self.em is not None
                      else torch.ones_like(self.ids, dtype=torch.bool)).flatten()
        self.aligned = self.align()
        self.locks = torch.zeros(8192, device="cuda", dtype=torch.int32)
        self.up_out = torch.zeros(self.m * 8, 1536, device="cuda", dtype=torch.bfloat16)
        self.x = torch.randn(self.m * 8, 768, device="cuda", dtype=torch.bfloat16)
        self.ref = torch.full((self.m * 8, 2048), float("nan"), device="cuda", dtype=torch.bfloat16)
        self.got = torch.full_like(self.ref, float("nan"))
        self.reduced = torch.empty_like(p["hidden_states"])

    def align(self):
        return mm.moe_align_block_size(self.ids, 8, 128, self.em, ignore_invalid_experts=True)

    def up(self):
        return mm.ops.moe_wna16_marlin_gemm(
            self.p["hidden_states"], self.up_out, self.p["w1"], None,
            self.p["w1_scale"], None, None, self.locks, *self.aligned, self.router,
            8, 8, False, mm.scalar_types.uint4b8, self.m, 1536, 2048, False, True, False)

    def silu(self):
        mm.apply_moe_activation(mm.MoEActivation.SILU, self.x, self.up_out,
                                topk_ids=self.ids, expert_map=self.em)

    def down(self, custom):
        fn = self.candidate if custom else mm.ops.moe_wna16_marlin_gemm
        return fn(self.x, self.got if custom else self.ref, self.p["w2"], None,
                  self.p["w2_scale"], None, None, self.locks, *self.aligned, self.router,
                  8, 1, True, mm.scalar_types.uint4b8, self.m * 8, 2048, 768, False, True, False)

    def reduce(self):
        mm.MarlinExperts.moe_sum(None, self.ref.view(self.m, 8, 2048),
                                self.reduced, self.ids, self.em)

    def check(self):
        require(torch.isnan(self.got[~self.valid]).all().item(), "wrote an absent EP row")
        return compare(self.ref[self.valid], self.got[self.valid])

    def layer(self, custom):
        # Use the pinned fused layer and the same callback as MarlinExperts.
        proxy = SimpleNamespace(**vars(mm.ops))
        if custom:
            proxy.moe_wna16_marlin_gemm = self.candidate
        out = torch.empty_like(self.p["hidden_states"])
        c13 = torch.empty_like(self.ref)
        c2 = torch.empty_like(self.x)

        def run():
            original = mm.ops
            mm.ops = proxy
            try:
                mm.fused_marlin_moe(
                    **self.p, bias1=None, bias2=None, quant_type_id=mm.scalar_types.uint4b8.id,
                    global_num_experts=128, workspace=self.locks, output=out,
                    intermediate_cache13=c13, intermediate_cache2=c2,
                    moe_sum=lambda *args: mm.MarlinExperts.moe_sum(None, *args))
            finally:
                mm.ops = original
            return out
        return run


def capture(fn):
    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        fn()
    graph.replay()
    return graph


def timed(functions, iterations):
    # Reuse addresses, interleave the two orders. CUDA events time graph
    # replays only. The hot repeatedly replayed layer can be L2-resident.
    graphs = [capture(f) for f in functions]
    records = [[] for _ in functions]
    for rnd in range(6):
        order = range(len(graphs)) if rnd % 2 == 0 else reversed(range(len(graphs)))
        for i in order:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(iterations):
                graphs[i].replay()
            end.record()
            end.synchronize()
            records[i].append(start.elapsed_time(end) * 1000 / iterations)
    return [dict(us=median(v), rounds_us=v) for v in records]


def hits(native, rows):
    torch.cuda.current_stream().synchronize()
    return native.counts().get(rows, 0)


def profile(case, native, iterations):
    case.up()
    case.silu()
    a, b = lambda: case.down(False), lambda: case.down(True)
    a()
    b()
    result = dict(e=case.e, rows=case.m, valid=case.valid.sum().item(),
                  padded=case.aligned[2].item(), down_error=case.check())
    active = case.ids.flatten()[case.valid].long()
    result["routes_by_global_expert"] = torch.bincount(active, minlength=128).tolist()
    layer_a, layer_b = case.layer(False), case.layer(True)
    before = hits(native, case.m)
    result["layer_error"] = compare(layer_a(), layer_b())
    require(hits(native, case.m) == before + 1, "layer missed the custom op")
    result["down_marlin"], result["down_b1k"] = timed([a, b], iterations)
    result["layer_marlin"], result["layer_b1k"] = timed([layer_a, layer_b], iterations)
    for name in ("align", "up", "silu", "reduce"):
        result[name] = timed([getattr(case, name)], iterations)[0]
    return result


def graph_test(case, native):
    # The registered op must be representable as a single full graph.
    def fn(x, out, w, s, locks, ids, experts, padded, router):
        case.candidate(x, out, w, None, s, None, None, locks, ids, experts,
                       padded, router, 8, 1, True, mm.scalar_types.uint4b8,
                       x.size(0), 2048, 768, False, True, False)
        return out
    compiled = torch.compile(fn, fullgraph=True, backend="inductor")
    args = (case.x, case.got, case.p["w2"], case.p["w2_scale"],
            case.locks, *case.aligned, case.router)
    case.down(False)
    before = hits(native, case.m)
    compiled(*args)
    require(hits(native, case.m) > before, "compiled path missed")
    case.check()
    graph = capture(lambda: case.down(True))
    before = hits(native, case.m)
    case.x.neg_()
    case.down(False)
    case.got.fill_(float("nan"))
    graph.replay()
    require(hits(native, case.m) == before + 1, "graph replay missed")
    case.check()
    # A captured grid must also honor a different active expert distribution.
    case.ids.copy_(torch.rand(case.m, 128, device="cuda").topk(8).indices.int())
    for dst, src in zip(case.aligned, case.align()):
        dst.copy_(src)
    if case.em is not None:
        case.valid = (case.em[case.ids.long()] >= 0).flatten()
    case.down(False)
    case.got.fill_(float("nan"))
    graph.replay()
    require(hits(native, case.m) == before + 2, "changed routes missed")
    case.check()


def known_weight_test(case):
    # Independent of the native GEMM. Repack one expert using pinned vLLM
    # and compare one route with a decoded BF16 matrix and an FP32 matmul.
    words = torch.randint(-(2**31), 2**31 - 1, (96, 2048), device="cuda", dtype=torch.int32)
    shifts = torch.arange(8, device="cuda", dtype=torch.int32) * 4
    q = ((words[:, None] >> shifts[None, :, None]) & 15).reshape(768, 2048) - 8
    scales = torch.rand(6, 2048, device="cuda").mul_(.01).bfloat16()
    dense = (q.float() * scales.float().repeat_interleave(128, 0)).bfloat16()
    e = int(case.ids[0, 0].item())
    case.p["w2"][e].copy_(mm.ops.gptq_marlin_repack(words, 768, 2048, 4))
    case.p["w2_scale"][e].copy_(scales.view(-1, 8, 8).transpose(1, 2).reshape(6, 2048))
    expected = (case.x[0].float() @ dense.float()).bfloat16() * case.router[0, 0].bfloat16()
    case.down(True)
    return compare(expected, case.got[0])


def suite(args, native, candidate):
    result = dict(checks=[], profiles=[])
    for e in (21, 22, 128):
        w = weights(e)
        for rows, pattern in ([(m, "random") for m in ROWS] +
                              [(24, "hot")] + ([(24, "empty")] if e != 128 else [])):
            case = Case(synthetic(w, rows, pattern), candidate)
            before = hits(native, rows)
            case.down(False)
            case.down(True)
            require(hits(native, rows) == before + 1, "unexpected dispatch fallback")
            result["checks"].append(dict(e=e, rows=rows, pattern=pattern,
                                         error=case.check()))
            if rows == 24 and pattern == "hot":
                graph_test(case, native)
            if (rows in (16, 19, 20, 21, 22, 24, 32) if e == 128 else rows in (12, 24, 48)):
                if pattern == "random":
                    result["profiles"].append(dict(source="synthetic",
                                                    **profile(case, native, args.iterations)))
        if e == 128:
            result["decoded_reference"] = known_weight_test(case)
        # Shape guard must actually call native Marlin for unlisted M.
        fallback = synthetic(w, 17, "hot")
        other = Case(fallback, candidate, allow_fallback=True)
        other.down(False)
        other.down(True)
        require(hits(native, 17) == 0, "unsupported M reached CUDA candidate")
        compare(other.ref[other.valid], other.got[other.valid])
        del fallback, other
        del w, case
    for path in args.sample:
        p = torch.load(path, weights_only=True, map_location="cpu")
        case = Case({k: None if t is None else t.cuda() for k, t in p.items()}, candidate)
        result["profiles"].append(dict(source=path.name, sample_sha256=digest(path),
                                        **profile(case, native, args.iterations)))
    return result


def write(path, obj):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", action="store_true", help="explicitly use the current, idle SM89 GPU")
    cli.add_argument("--proof", type=Path, default=HERE / "proof.json")
    cli.add_argument("--out", type=Path, default=HERE / "bench.json")
    cli.add_argument("--sample", type=Path, action="append", default=[])
    cli.add_argument("--iterations", type=int, default=20)
    args = cli.parse_args()
    if not args.gpu or os.getenv("B1_K", "off") != "off" or args.iterations < 1:
        cli.error("requires --gpu, B1_K=off and positive iterations")
    if args.proof.resolve() == args.out.resolve():
        cli.error("proof and benchmark paths must differ")
    global torch, mm
    import torch
    from vllm.model_executor.layers.fused_moe.experts import marlin_moe as mm
    # Invalidate prior approval before exercising this build.
    write(args.proof, {"passed": False})
    require(torch.cuda.get_device_capability() == (8, 9), "requires SM89")
    env = fingerprint(mm, torch)
    require(env["vllm"] == PIN, "wrong vLLM")
    torch.manual_seed(1229)
    torch.set_float32_matmul_precision("highest")
    native = Native()
    candidate = bind(mm, torch, native, None, set(ROWS), True, diagnostic=False)
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        result = suite(args, native, candidate)
        torch.cuda.current_stream().synchronize()
    proof = dict(passed=True, graph=True, compiled=True, experts=[21, 22, 128],
                 rows=list(ROWS), fingerprint=env, gpu=torch.cuda.get_device_name())
    write(args.out, dict(**result, **proof, iterations=args.iterations,
                         seed=1229, device_counts=native.counts()))
    write(args.proof, dict(**proof, benchmark_sha256=digest(args.out)))
    print(f"Numeric/dispatch self-test passed. Compare measured times in {args.out}")


if __name__ == "__main__":
    main()
