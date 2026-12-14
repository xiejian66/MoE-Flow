"""CPU-only layout, dispatch, and proof checks. No server or GPU required."""

from pathlib import Path
from types import SimpleNamespace as NS
import inspect
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernel import runtime as rt


class LayoutTests(unittest.TestCase):
    def test_bias_bits(self):
        def f(bits):
            return struct.unpack("<f", struct.pack("<I", bits << 16))[0]
        for q in range(16):
            self.assertEqual(f(0x4300 | q) + f(0xc308), q - 8)

    def test_whole_marlin_tile(self):
        # Independent reference: enumerate physical (k,n) in a 16x64 tile.
        # The inverse below is the order used in gptq_marlin_repack.cu.
        cell = {}
        for k in range(16):
            for n in range(64):
                lane = (n % 8) * 4 + (k % 8) // 2
                word = lane * 4 + n // 16
                nibble = 4 * (k % 2) + 2 * ((n // 8) % 2) + k // 8
                cell[word, nibble] = (k, n)
        self.assertEqual(len(cell), 16 * 64)
        # PTX A register order, packed pairs at bit shifts 0,8,4,12.
        for lane in range(32):
            row, sub = divmod(lane, 4)
            for j in range(4):
                for reg, shift in enumerate((0, 8, 4, 12)):
                    for half in range(2):
                        k = 2 * sub + 8 * (reg // 2) + half
                        n = row + j * 16 + 8 * (reg % 2)
                        self.assertEqual(cell[lane * 4 + j, shift // 4 + half * 4], (k, n))
                        self.assertEqual((n % 8) * 8 + n // 8, 8 * row + j * 2 + reg % 2)

    def test_tensor_core_tile(self):
        # Reconstruct one MMA output from the A/B fragment owners for each
        # accumulator lane. Routes include padding, a permutation and holes.
        sorted_ids = (5, 22, 0, 19, 1, 24, 24, 24)
        a, b, got = {}, {}, {}
        for lane in range(32):
            row, sub = divmod(lane, 4)
            for i in range(4):
                k = 2 * sub + i % 2 + 8 * (i // 2)
                r = sorted_ids[row]
                b[k, row] = (1 + r * 3 + k) if r < 24 else 0
                for half in range(2):
                    n = row + 8 * half
                    a[n, k] = (n + 3 * k) % 16 - 8
        for lane in range(32):
            row, sub = divmod(lane, 4)
            for i in range(4):
                n = row + 8 * (i // 2)
                col = sub * 2 + i % 2
                r = sorted_ids[col]
                if r < 24:
                    self.assertNotIn((r, n), got)
                    got[r, n] = sum(a[n, k] * b[k, col] for k in range(16))
        expected = {(r, n): sum(((n + 3 * k) % 16 - 8) * (1 + r * 3 + k)
                                 for k in range(16))
                    for r in set(sorted_ids) - {24} for n in range(16)}
        self.assertEqual(got, expected)

    def test_warp_bounds(self):
        for e in (21, 22, 128):
            end_w = ((e - 1) * 48 * 32 + 31) * 32 + 31 + 47 * 1024
            end_s = ((e - 1) * 6 * 32 + 31) * 8 + 7 + 5 * 256
            self.assertEqual((end_w + 1) * 16, e * 48 * 4096 * 4)
            self.assertEqual((end_s + 1) * 16, e * 6 * 2048 * 2)
        for m in rt.ROWS:
            routes = 8 * m
            self.assertEqual((routes - 1) * 384 + 3 + 47 * 8 + 4, routes * 384 - 1)
            self.assertEqual((routes - 1) * 2048 + 31 * 64 + 3 * 16 + 7 + 8,
                             routes * 2048 - 1)


def fake_inputs(rows=24, e=128):
    dev = NS(index=0)
    def tensor(shape, dtype):
        return NS(shape=shape, ndim=len(shape), dtype=dtype, is_cuda=True,
                  is_contiguous=lambda: True, device=dev, nbytes=16)
    torch = NS(bfloat16="bf", int32="i", float32="f",
               cuda=NS(current_device=lambda: 0, get_device_capability=lambda dev: (8, 9)))
    m = 8 * rows
    cap = m + 128 * 7 if m >= 128 else min(m * 8, m + 128 * 7)
    return torch, [tensor((m, 768), "bf"), tensor((m, 2048), "bf"),
                   tensor((e, 48, 4096), "i"), tensor((e, 6, 2048), "bf"),
                   tensor((cap,), "i"), tensor((cap // 8,), "i"),
                   tensor((1,), "i"), tensor((rows, 8), "f")]


class DispatchTests(unittest.TestCase):
    def test_shape_device_guards(self):
        for e in (21, 22, 128):
            for rows in rt.ROWS:
                torch, args = fake_inputs(rows, e)
                layout = "pp2" if e == 128 else "ep6"
                self.assertFalse(rt.reject(torch, args, layout, rt.ROWS))
        for change in ("shape", "device", "dtype", "stride", "capability"):
            torch, args = fake_inputs()
            if change == "shape":
                args[4].shape = (1,)
            elif change == "device":
                args[-1].device = NS(index=1)
            elif change == "dtype":
                args[0].dtype = "fp16"
            elif change == "stride":
                args[2].is_contiguous = lambda: False
            else:
                torch.cuda.get_device_capability = lambda dev: (9, 0)
            self.assertTrue(rt.reject(torch, args, "pp2", rt.ROWS))
        self.assertEqual(rt.reject(*fake_inputs(65), "pp2", rt.ROWS), "rows")
        self.assertEqual(rt.reject(*fake_inputs(24, 22), "pp2", rt.ROWS), "experts")

    def test_alignment_and_no_alias(self):
        _, args = fake_inputs()
        ptr = [16 * (i + 1) for i in range(8)]
        self.assertFalse(rt.pointer_error(args, ptr))
        ptr[2] += 4
        self.assertEqual(rt.pointer_error(args, ptr), "alignment")
        ptr[2] = ptr[1]
        self.assertEqual(rt.pointer_error(args, ptr), "overlap")

    def test_approval(self):
        expected = {"vllm": rt.PIN, "library": "good"}
        proof = dict(fingerprint=expected, passed=True, graph=True, compiled=True,
                     experts=[21, 22, 128], rows=list(rt.ROWS))
        rt.check_proof(proof, expected)
        for key in proof:
            with self.assertRaises(ValueError):
                rt.check_proof({**proof, key: None}, expected)
        with self.assertRaises(ValueError):
            rt.check_proof(proof, {**expected, "library": "changed"})
        with patch.dict(os.environ, B1_K_ROWS="19,21,24"):
            self.assertEqual(rt.allowed_rows(), {19, 21, 24})
        with patch.dict(os.environ, B1_K_ROWS="24,65"):
            with self.assertRaises(ValueError):
                rt.allowed_rows()

    def test_import_hook(self):
        # Use a clean interpreter, including when run in a vLLM installation.
        script = """
import sys
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
import kernel
kernel.install()
kernel.install()
assert 'torch' not in sys.modules and 'vllm' not in sys.modules
assert sum(isinstance(f, kernel._Find) for f in sys.meta_path) == int(sys.argv[2])
"""
        for mode, enabled in (("off", 0), ("on", 1)):
            env = dict(os.environ, B1_K=mode, MOE_LAYOUT="pp2")
            subprocess.run([sys.executable, "-ISB", "-c", script, str(ROOT),
                            str(enabled)], env=env, check=True)

    def test_counts_not_spammed(self):
        from kernel import event
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, MOE_EVENT_DIR=root):
            for _ in range(10):
                event("cpu_test", "unit", 22)
            lines = next(Path(root).glob("kernel-*.jsonl")).read_text().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["rows"], 22)

    def test_meta_if_cpu_torch(self):
        try:
            import torch
        except ImportError:
            self.skipTest("no optional CPU torch")
        if torch.version.cuda is not None:
            self.skipTest("only trace with CPU torch here")
        from torch._subclasses.fake_tensor import FakeTensorMode
        calls = []

        def original(*args):
            calls.append(args)
            return args[1]
        original.__signature__ = inspect.Signature([
            inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for n in rt.ABI.split()])
        mm = NS(ops=NS(moe_wna16_marlin_gemm=original), scalar_types=NS(uint4b8=NS(id=4)))
        fn = rt.bind(mm, torch, None, "pp2", {24}, False, diagnostic=False)
        def call(x, out, w, s, locks, ids, e, padded, r):
            return fn(x, out, w, None, s, None, None, locks, ids, e, padded, r,
                      8, 1, True, mm.scalar_types.uint4b8, x.size(0), 2048, 768, False, True, False)
        with FakeTensorMode():
            types = dict(i=torch.int32, bf=torch.bfloat16, f=torch.float32)
            args = [torch.empty(t.shape, dtype=types[t.dtype], device="cuda")
                    for t in fake_inputs()[1]]
            x, out, w, s, ids, e, padded, r = args
            locks = torch.empty(8192, dtype=torch.int32, device="cuda")
            for topk in (8, 1):
                y = fn(x, out, w, None, s, None, None, locks, ids, e, padded, r,
                       8, topk, True, mm.scalar_types.uint4b8, 192, 2048, 768, False, True, False)
                self.assertIs(y, out)
            compiled = torch.compile(call, backend="eager", fullgraph=True)
            self.assertIs(compiled(x, out, w, s, locks, ids, e, padded, r), out)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][13], 8)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
