"""L: six-rank, single-heavy BF16 combine via out-of-place PyNccl AllReduce.

Only the host submission path is recorded. Changed reduction order may change
BF16 bits. No fallback or retry is allowed once a candidate call is selected.
"""
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

MOD = "vllm.distributed.device_communicators.cuda_communicator"
WORLD = 6
WIDTH = 2048
LAYERS = 48
MARKER = (
    '        world_size = self.world_size\n'
    '        pynccl_comm = self.pynccl_comm\n'
    '        assert pynccl_comm is not None\n'
    '        assert not pynccl_comm.disabled, "reduce_scatterv requires PyNccl"'
)
ADDITION = (
    '        if dim == 0 and self.world_size == 6:\n'
    '            from ep_reduce import combine as _b1_combine\n'
    '            _b1_local = _b1_combine(self, input_, sizes, output, envs.VLLM_BATCH_INVARIANT)\n'
    '            if _b1_local is not None:\n'
    '                return _b1_local\n'
)


def install(patches):
    if os.getenv("MOE_LAYOUT") != "ep6" or os.getenv("B1_EP_REDUCE") != "1":
        raise ValueError("L requires enabled EP6 layout")
    if MOD in sys.modules or any(mark == MARKER for mark, _ in patches.get(MOD, ())):
        raise RuntimeError("install L exactly once before vLLM import")
    patches.setdefault(MOD, []).append((MARKER, ADDITION))


def eligible(sizes):
    # Never use local rank sizes, tensor layout or allocation status for routing.
    return (isinstance(sizes, (list, tuple)) and len(sizes) == WORLD
            and all(type(n) is int and 0 < n <= 256 for n in sizes)
            and sum(n >= 32 for n in sizes) == 1)


def _check(ok, why):
    if not ok:
        raise RuntimeError("L: " + why)


def _cuda_context(tensor):
    import torch
    from vllm.utils.torch_utils import current_stream
    _check(tensor.is_cuda and tensor.device.index == torch.cuda.current_device()
           and not torch.cuda.is_current_stream_capturing()
           and current_stream().cuda_stream == torch.cuda.current_stream().cuda_stream,
           "expected eager execution on the active PyNccl stream")


def _transfer(coord, x, sizes, output):
    import torch
    comm = coord.pynccl_comm
    rank = coord.rank_in_group
    _check(comm is not None and comm.available and not comm.disabled and
           comm.world_size == WORLD and 0 <= rank < WORLD and comm.rank == rank
           and comm.device == x.device, "communicator contract")
    _check(x.layout == torch.strided and x.dtype == torch.bfloat16
           and x.shape == (sum(sizes), WIDTH), "expected [sum(sizes),2048] BF16")
    n = sizes[rank]
    if output is not None:
        _check(output.layout == torch.strided and output.device == x.device
               and output.dtype == x.dtype and output.shape == (n, WIDTH)
               and output.is_contiguous() and
               output.untyped_storage().data_ptr() != x.untyped_storage().data_ptr(),
               "invalid or aliased caller output")
    _cuda_context(x)
    src = x.movedim(0, 0).contiguous()
    # PyNccl allocates a fresh result when out_tensor is omitted.
    full = comm.all_reduce(src)
    _check(full is not None and full.shape == src.shape and full.dtype == src.dtype
           and full.device == src.device and full.is_contiguous()
           and full.untyped_storage().data_ptr() != src.untyped_storage().data_ptr(),
           "unexpected AllReduce output")
    start = sum(sizes[:rank])
    local = full[start:start+n]
    return local if output is None else output.copy_(local)


class _Journal:
    def __init__(self):
        self.file = None
        self.key = None
        self.seq = 0
        self.calls = 0
        self.busy = False
        self.failed = False

    def write(self, event, **fields):
        if self.file is None:
            path = Path(os.environ["MOE_EVENT_DIR"]) / f"ep-reduce-{os.getpid()}.jsonl"
            self.file = path.open("x", buffering=1)
        self.file.write(json.dumps(dict(event=event, seq=self.seq, **fields),
                                   separators=(",", ":")) + "\n")

    def submit(self, coord, x, sizes, output, group):
        key = (coord.rank_in_group, tuple(sizes),
               "return" if output is None else "into", group)
        if not self.calls:
            self.seq += 1
            self.key = key
            # A start record exposes a final partial group or a failed collective.
            self.write("begin", rank=key[0], sizes=key[1], api=key[2], group=group,
                       dtype="bfloat16", width=WIDTH, first_us=time.monotonic_ns()//1000)
        else:
            _check(key == self.key, "contract changed inside a 48-call group")
        result = _transfer(coord, x, sizes, output)
        self.calls += 1
        if self.calls == LAYERS:
            self.write("end", rank=key[0], calls=LAYERS, us=time.monotonic_ns()//1000)
            self.calls = 0
        return result


_journal = _Journal()


def combine(coord, x, sizes, output, invariant):
    j = _journal
    _check(not j.failed and not j.busy, "failed or overlapping host submissions")
    group = coord.unique_name.partition(":")[0]
    if (coord.world_size != WORLD or group not in ("dp", "ep")
            or invariant or not eligible(sizes)):
        if j.calls:
            j.failed = True
            raise RuntimeError("L: native call interrupted a 48-call group")
        return None
    j.busy = True
    try:
        return j.submit(coord, x, sizes, output, group)
    except BaseException:
        j.failed = True
        raise
    finally:
        j.busy = False


def _records(path):
    raw = path.read_bytes()
    _check(raw.endswith(b"\n"), "empty or unclosed log")
    lines = list(map(json.loads, raw.splitlines()))
    _check(len(lines) % 2 == 0, "unfinished final group")
    rank = lines[0]["rank"]
    _check(type(rank) is int and 0 <= rank < WORLD, "invalid rank")
    records = []
    previous = -1
    for seq, (begin, end) in enumerate(zip(lines[::2], lines[1::2], strict=True), 1):
        _check(begin["event"] == "begin" and end["event"] == "end"
               and begin["rank"] == end["rank"] == rank
               and begin["seq"] == end["seq"] == seq and end["calls"] == LAYERS
               and begin["api"] in ("into", "return") and begin["group"] in ("dp", "ep")
               and begin["width"] == WIDTH and begin["dtype"] == "bfloat16"
               and eligible(begin["sizes"]) and type(begin["first_us"]) is int
               and type(end["us"]) is int and previous <= begin["first_us"] <= end["us"],
               "invalid rank, sequence, geometry or interval")
        previous = end["us"]
        records.append(dict(begin, us=previous, calls=LAYERS, event="host_submissions"))
    return rank, records


def audit(root, start, stop):
    _check(start < stop, "invalid scoring interval")
    lanes = {}
    for path in sorted(Path(root).glob("ep-reduce-*.jsonl")):
        rank, records = _records(path)
        _check(rank not in lanes, "duplicate rank")
        lanes[rank] = records
    if not lanes:
        return dict(matched=0, recorded=0, reason="no L submission records")
    _check(set(lanes) == set(range(WORLD)) and len({len(x) for x in lanes.values()}) == 1,
           "missing rank or unequal coverage")
    first = last = None
    matched = boundary = total = 0
    apis, groups, heavy = Counter(), Counter(), Counter()
    for bundle in zip(*(lanes[i] for i in range(WORLD)), strict=True):
        ref = bundle[0]
        _check(all(r[k] == ref[k] for r in bundle for k in
                   ("seq", "sizes", "calls", "api", "group", "dtype", "width")),
               "six-rank contract mismatch")
        t0, t1 = min(r["first_us"] for r in bundle), max(r["us"] for r in bundle)
        if start <= t0 and t1 < stop:
            matched += 1
            sizes = ref["sizes"]
            total += sum(sizes) * WIDTH * 2 * LAYERS
            apis[ref["api"]] += 1
            groups[ref["group"]] += 1
            heavy[str(sizes.index(max(sizes)))] += 1
            last = dict(seq=ref["seq"], first_us=t0, us=t1, sizes=sizes,
                        api=ref["api"], group=ref["group"])
            if first is None:
                first = last
        elif t1 >= start and t0 < stop:
            boundary += 1
    return dict(matched=matched, boundary=boundary, recorded=len(lanes[0]),
                calls_per_rank=LAYERS*matched, first=first, last=last,
                api_counts=dict(apis), groups=dict(groups), heavy_rank_counts=dict(heavy),
                logical_allreduce_input_bytes_per_rank=total, host_submissions_only=True)
