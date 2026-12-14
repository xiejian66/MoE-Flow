"""Generate isolated SM89 diagnostic builds from the frozen K source."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


FROZEN = "8615e8377f34c737b349ffdcdf69c12716e3183c67ca505b7a3ead0990e48d8f"
VARIANTS = ("w2", "w2_stride", "w2_cg", "w13")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError("unexpected source near " + before)
    return text.replace(before, after)


def generate(source, variant, sms):
    if variant not in VARIANTS or not 1 <= sms <= 256:
        raise ValueError((variant, sms))
    if hashlib.sha256(source.encode()).hexdigest() != FROZEN:
        raise ValueError("expected original B1-K down.cu")
    if variant == "w2_stride":
        # Eight 4-warp CTAs per SM. Each CTA advances through aligned
        # expert blocks. The number of valid blocks always stays on device.
        source = replace(source, """  const int base = blockIdx.y * 8;
  if (base + 8 > *padded) return;
  const int e = experts[blockIdx.y];
  if (static_cast<U>(e) >= static_cast<U>(local_e)) return;""",
                         """  const int end = *padded / 8;
  for (int block = blockIdx.y; block < end; block += gridDim.y) {
  const int base = block * 8;
  const int e = experts[block];
  if (static_cast<U>(e) >= static_cast<U>(local_e)) continue;""")
        source = replace(source, "}\n}  // namespace b1k", "  }\n}\n}  // namespace b1k")
        source = replace(source, "const dim3 grid(N / (64 * WARPS), blocks);",
                         f"const dim3 grid(N / (64 * WARPS), blocks < {sms} ? blocks : {sms});")
    if variant == "w2_cg":
        # Only the packed weight fetch changes. Keep activations and scales cacheable.
        source = replace(source, "const uint4 q = wr[kt * (N / 2)];",
                         "const uint4 q = __ldcg(wr + kt * (N / 2));")
    if variant == "w13":
        # Gate/up: read the token once per route, leave router multiplication
        # to native W2. Each output is contiguous [M*8, 1536], including both
        # halves of gated SiLU in the order chosen by vLLM's repacker.
        source = replace(source, "K = 768, N = 2048", "K = 2048, N = 1536")
        source = replace(source, "(valid ? id : 0)", "(valid ? id / 8 : 0)")
        source = replace(source, "      const U a = bf16(router[r]) * 0x10001u;", "")
        source = replace(source, "const U y = mul2(v, a);", "const U y = v;")
        source = replace(source, "W2, symmetric", "W13, symmetric")
        source = replace(source, "[E,48,4096]", "[E,128,3072]")
        source = replace(source, "Match vLLM's BF16 round-before-router-multiply.",
                         "Round to BF16 before native gated SiLU.")
    # Avoid inter-library device symbols when multiple builds are loaded.
    if variant != "w2":
        source = source.replace("b1k_down_sm89", f"b1k_{variant}_sm89")
        source = source.replace("namespace b1k", "namespace k_" + variant)
        source = source.replace("b1k::", "k_" + variant + "::")
    return source


def build(args):
    directory = args.out.resolve()
    if directory.is_relative_to(args.bundle.resolve()):
        raise ValueError("build outside the scoring bundle")
    src = args.bundle / "b1/kernel/down.cu"
    source = src.read_text(encoding="utf8")
    variants = {v: generate(source, v, args.sms) for v in args.variants}
    if len(variants) != len(args.variants):
        raise ValueError("duplicate variant")
    directory.mkdir(parents=True, exist_ok=False)
    version = subprocess.check_output([args.nvcc, "--version"], text=True)
    print(version, flush=True)
    manifest = dict(nvcc=version, sms=args.sms, input_sha256=FROZEN,
                    generator_sha256=sha(Path(__file__)), builds={})
    for kind, code in variants.items():
        cu = directory / (kind + ".cu")
        lib = cu.with_suffix(".so")
        cu.write_bytes(code.encode())
        cmd = [args.nvcc, "-O3", "-std=c++17", "--shared", "-Xcompiler=-fPIC",
               "--cudart=shared", "-gencode", "arch=compute_89,code=sm_89",
               "-Xptxas=-v", "-lineinfo", cu.name, "-o", lib.name]
        with cu.with_suffix(".log").open("w") as f:
            proc = subprocess.run(cmd, cwd=directory, stdout=f, stderr=subprocess.STDOUT)
        print(kind, cu.with_suffix(".log").read_text(), flush=True)
        proc.check_returncode()
        manifest["builds"][kind] = dict(command=cmd, source=sha(cu), library=sha(lib))
    (directory / "builds.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", default=os.environ.get("NVCC", "nvcc"))
    parser.add_argument("--bundle", default=Path(__file__).resolve().parents[2], type=Path, help="repository root")
    parser.add_argument("--out", required=True, type=Path, help="new standalone build directory")
    parser.add_argument("--sms", type=int, default=34, help="SM count of the target GPU")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    build(parser.parse_args())
