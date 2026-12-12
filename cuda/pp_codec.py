"""Qwen PP wire adapter for the handoff's CUDA C++ kernels (width 2048)."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path

import torch

WIDTH = 2048
RAW_BYTES = 8192
INT8_BYTES = 6176
MODES = ("native", "C0", "C1", "C2", "C3")
MAP_ROWS = 4096


class RowMap(ctypes.Structure):
    _fields_ = [("quant_bits", ctypes.c_uint32*(MAP_ROWS//32)),
                ("quant_before", ctypes.c_uint16*(MAP_ROWS//32))]


@lru_cache(128)
def row_maps(segments):
    """Prepare per-launch kernel parameters on the host; keep wire row order."""
    rows = sum(raw+quant for raw,quant in segments)
    total_maps = (rows+MAP_ROWS-1)//MAP_ROWS
    maps = [RowMap() for _ in range(total_maps)]
    row = 0
    for raw,quant in segments:
        row += raw
        end = row+quant
        while row < end:
            bit = row%32
            count = min(32-bit,end-row)
            maps[row//MAP_ROWS].quant_bits[(row%MAP_ROWS)//32] |= ((1<<count)-1)<<bit
            row += count
    chunks = []
    offset = 0
    for i, descriptor in enumerate(maps):
        size = min(rows-i*MAP_ROWS,MAP_ROWS)
        compressed_before = 0
        for word in range((size+31)//32):
            descriptor.quant_before[word] = compressed_before
            compressed_before += descriptor.quant_bits[word].bit_count()
        chunks.append((i*MAP_ROWS, size, offset, descriptor))
        offset += size*RAW_BYTES - compressed_before*(RAW_BYTES-INT8_BYTES)
    return chunks


def row_runs(batch, rows):
    """Return (count, is_prefill) runs in the runner's actual packed order.

    Padding remains lossless in C1. The caller rejects speculative and PCP
    layouts, for which the CPU-side query offsets need not match the wire.
    """
    if batch.num_draft_tokens or batch.pcp is not None or batch.num_admitted_draft_tokens is not None:
        raise ValueError("unsupported speculative or PCP row layout")
    offsets = batch.query_start_loc_np[:batch.num_reqs + 1]
    if (len(offsets) != batch.num_reqs + 1 or int(offsets[0]) != 0
            or int(offsets[-1]) != batch.num_tokens
            or not batch.num_tokens <= rows <= batch.num_tokens_after_padding):
        raise ValueError("row count or padding disagrees with the runner")
    runs = []

    def append(count, prefill):
        if count > 0:
            if runs and runs[-1][1] == prefill:
                runs[-1] = (runs[-1][0] + count, prefill)
            else:
                runs.append((count, prefill))

    for i in range(batch.num_reqs):
        count = int(offsets[i + 1]) - int(offsets[i])
        if count != int(batch.num_scheduled_tokens[i]) or count < 0:
            raise ValueError("query offsets disagree with scheduled rows")
        remaining = int(batch.prefill_len_np[i]) - int(batch.num_computed_prefill_tokens_np[i])
        prefill = min(count, max(remaining, 0))
        append(prefill, True)
        append(count - prefill, False)
    append(rows - batch.num_tokens, False)
    return runs


def packet_layout(mode, rows, runs=()):
    """A segment has raw rows followed by INT8 rows and maps to one launch."""
    if mode == "C0":
        return [(rows, 0)] if rows else []
    if mode in ("C2", "C3"):
        return [(0, rows)] if rows else []
    if mode != "C1" or sum(count for count, _ in runs) != rows:
        raise ValueError("C1 requires one row type for every physical row")
    segments = []
    for count, compress in runs:
        if compress and segments and segments[-1][1] == 0:
            segments[-1] = (segments[-1][0], count)
        else:
            segments.append((0, count) if compress else (count, 0))
    return segments


def wire_bytes(segments):
    return sum(raw * RAW_BYTES + quant * INT8_BYTES for raw, quant in segments)


class Codec:
    def __init__(self, library=None, backend=None):
        self.backend = backend or os.environ.get("MOE_PP_BACKEND", "segments")
        if self.backend not in ("segments","bitmap"):
            raise ValueError("MOE_PP_BACKEND must be segments or bitmap")
        name = "libboundary_rows.so" if self.backend == "bitmap" else "libboundary.so"
        path = library or os.environ.get("MOE_PP_LIB") or Path(__file__).with_name(name)
        self.lib = ctypes.CDLL(str(Path(path).resolve()))
        ptr, num = ctypes.c_void_p, ctypes.c_int
        if self.backend == "bitmap":
            self.lib.pack_boundary_bitmap.argtypes = [ptr, ptr, ptr, num, ctypes.POINTER(RowMap), num, ptr]
            self.lib.unpack_boundary_bitmap.argtypes = [ptr, ptr, ptr, num, ctypes.POINTER(RowMap), ptr]
            self.lib.pack_boundary_bitmap.restype = self.lib.unpack_boundary_bitmap.restype = num
            return
        self.lib.pack_boundary.argtypes = [ptr, ptr, ptr, num, num, num, ptr]
        self.lib.unpack_boundary.argtypes = [ptr, ptr, ptr, num, num, ptr]
        self.lib.pack_boundary.restype = self.lib.unpack_boundary.restype = num

    @staticmethod
    def compatible(hidden, residual):
        return (isinstance(hidden, torch.Tensor) and isinstance(residual, torch.Tensor)
                and hidden.ndim == 2 and hidden.shape[1] == WIDTH
                and hidden.shape == residual.shape and hidden.dtype == residual.dtype == torch.bfloat16
                and hidden.device == residual.device and hidden.is_cuda
                and hidden.is_contiguous() and residual.is_contiguous()
                and hidden.data_ptr() % 8 == residual.data_ptr() % 8 == 0)

    def launch(self, hidden, residual, wire, segments, *, unpack=False, split=False):
        if not self.compatible(hidden, residual):
            raise ValueError("expected aligned contiguous CUDA BF16 hidden and residual")
        if (wire.dtype != torch.uint8 or wire.ndim != 1 or not wire.is_contiguous()
                or wire.device != hidden.device or wire.data_ptr() % 8
                or any(a < 0 or b < 0 for a, b in segments)
                or wire.numel() != wire_bytes(segments)
                or sum(a + b for a, b in segments) != hidden.shape[0]):
            raise ValueError("packet layout disagrees with tensors")
        with torch.cuda.device(hidden.device):
            stream = torch.cuda.current_stream().cuda_stream
            if self.backend == "bitmap":
                for start, count, offset, descriptor in row_maps(tuple(map(tuple,segments))):
                    h = hidden.data_ptr() + start * WIDTH * 2
                    r = residual.data_ptr() + start * WIDTH * 2
                    w = wire.data_ptr() + offset
                    if unpack:
                        error = self.lib.unpack_boundary_bitmap(w, h, r, count, ctypes.byref(descriptor), stream)
                    else:
                        error = self.lib.pack_boundary_bitmap(h, r, w, count, ctypes.byref(descriptor), int(split), stream)
                    if error:
                        raise RuntimeError(f"CUDA bitmap launch failed with error {error}")
                return
            offset = row = 0
            for raw, quant in segments:
                count = raw + quant
                h = hidden.data_ptr() + row * WIDTH * 2
                r = residual.data_ptr() + row * WIDTH * 2
                w = wire.data_ptr() + offset
                if unpack:
                    error = self.lib.unpack_boundary(w, h, r, count, raw, stream)
                else:
                    error = self.lib.pack_boundary(h, r, w, count, raw, int(split), stream)
                if error:
                    raise RuntimeError(f"CUDA boundary launch failed with error {error}")
                offset += raw * RAW_BYTES + quant * INT8_BYTES
                row += count
