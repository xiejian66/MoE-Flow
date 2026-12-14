"""EPtrace: bounded host + CUDA event diagnostics outside the EP6 communicator.

Only install in dedicated non-scoring workers. No import-time CUDA dependency.
"""
from collections import deque
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time


PS = "vllm.distributed.parallel_state"
RUNNER = "vllm.v1.worker.gpu.model_runner"
LAYERS = 48
EVENTS = 4 * LAYERS
POOL = 2

# Insert only before the exact native delegates. Inner E's single-Tensor call
# re-enters CudaCommunicator, not GroupCoordinator.
ANCHORS = {
    PS: [
        ('        return self.device_communicator.all_gatherv(input_, dim, sizes)',
         '        if dim == 0 and self.world_size == 6 and sizes is not None and isinstance(input_, list):\n'
         '            from ep_timing import invoke as _b1_trace\n'
         '            return _b1_trace(self.device_communicator, "ag", input_, sizes)\n'),
        ('        return self.device_communicator.reduce_scatterv(input_, dim, sizes)',
         '        if dim == 0 and self.world_size == 6 and sizes is not None:\n'
         '            from ep_timing import invoke as _b1_trace\n'
         '            return _b1_trace(self.device_communicator, "return", input_, sizes)\n'),
        ('        return self.device_communicator.reduce_scatterv_into_output(\n'
         '            input_, output, dim, sizes\n'
         '        )',
         '        if dim == 0 and self.world_size == 6 and sizes is not None:\n'
         '            from ep_timing import invoke as _b1_trace\n'
         '            return _b1_trace(self.device_communicator, "into", input_, sizes, output)\n'),
    ],
    RUNNER: [
        ('        if not dummy_run:\n'
         '            self.draft_tokens_handler.begin_step(scheduler_output)',
         '        from ep_timing import before_forward as _b1_before_forward\n'
         '        _b1_before_forward(dummy_run)\n'),
        ('        if current_platform.is_rocm():\n'
         "            # RCCL's ncclCommAbort waits for live graphs that captured the comm:",
         '        from ep_timing import close as _b1_trace_close\n'
         '        _b1_trace_close()\n'),
    ]
}


def _check(value, message):
    if not value:
        raise RuntimeError("EPtrace: " + message)


def _options():
    every = int(os.getenv("B1_EP_TIMING_EVERY", "8"))
    limit = int(os.getenv("B1_EP_TIMING_MAX", "96"))
    _check(1 <= every <= 1024 and 1 <= limit <= 256, "sampling bounds")
    return every,limit


def install(patches):
    _check(os.getenv("MOE_LAYOUT") == "ep6" and os.getenv("B1_EP_TIMING") == "1",
           "explicit EP6 diagnostic mode required")
    _check(os.getenv("B1_P_COLLECTIVES") != "1", "disable competing collective probes")
    _options()
    for mod, items in ANCHORS.items():
        _check(mod not in sys.modules, "install before vLLM import")
        known = {k for k,_ in patches.get(mod, ())}
        _check(all(marker not in known for marker,_ in items), "duplicate anchor")
    for mod, items in ANCHORS.items():
        patches.setdefault(mod, []).extend(items)


def mixed(sizes):
    return (isinstance(sizes,(list,tuple)) and len(sizes) == 6
            and all(type(n) is int for n in sizes)
            and 0 < min(sizes) < 32 <= max(sizes) <= 256)


def _delegate(comm, op, x, sizes, output):
    if op == "ag":
        return comm.all_gatherv(x, 0, sizes)
    if op == "into":
        return comm.reduce_scatterv_into_output(x, output, 0, sizes)
    return comm.reduce_scatterv(x, 0, sizes)


class _Cuda:
    def __init__(self):
        import torch
        from vllm.utils.torch_utils import current_stream
        self.cuda = torch.cuda
        self.current_stream = current_stream
        self.device = torch.device("cuda", self.cuda.current_device())

    def stream(self):
        s = self.current_stream()
        _check(not self.cuda.is_current_stream_capturing() and
               self.cuda.current_device() == self.device.index and
               s.cuda_stream == self.cuda.current_stream().cuda_stream,
               "need the same eager CUDA and PyNccl stream")
        return s

    def event(self):
        return self.cuda.Event(enable_timing=True)


class _Slot:
    def __init__(self, device, index, stream):
        self.index = index
        self.events = [device.event() for _ in range(EVENTS)]
        # First record lazily materializes CUDA events outside the timed calls.
        for event in self.events:
            event.record(stream)
        self.warming = True
        self.host = [0]*EVENTS
        self.stream = None
        self.seq = None

    def ready(self):
        return self.events[-1].query() and all(e.query() for e in self.events[:-1])

    def durations(self):
        # Caller checked all events. These intervals form a disjoint partition
        # of this stream from AG1 start through RS48 end.
        ev = self.events
        spans = [round(ev[i].elapsed_time(ev[i+1])*1e6) for i in range(EVENTS-1)]
        total = round(ev[0].elapsed_time(ev[-1])*1e6)
        _check(min(spans) >= 0 and total > 0, "invalid elapsed time")
        return spans, total


def _fields(tensors, n, device):
    _check(all(t.ndim == 2 and t.shape[0] == n and t.device == device for t in tensors),
           "unexpected input rows or device")
    return [[t.shape[1],str(t.dtype)] for t in tensors]


class Trace:
    def __init__(self, device, emit, every, limit):
        self.device = device
        self.emit = emit
        self.every = every
        self.limit = limit
        bootstrap = device.stream()
        self.free = deque(_Slot(device,i,bootstrap) for i in range(POOL))
        self.waiting = deque()
        self.active = None
        self.step = self.seq = self.l_seq = self.count = 0
        self.attempts = self.dropped = self.read = 0
        self.rank = None
        self.dummy = None
        self.closed = False
        self.key = None

    def before(self, dummy):
        _check(not self.closed and self.count == 0, "incomplete previous 48-layer pass")
        self.step += 1
        self.dummy = bool(dummy)
        if self.waiting:
            self.poll()

    def poll(self):
        if not self.waiting or not self.waiting[0].ready():
            return False
        slot = self.waiting.popleft()
        times, total = slot.durations()
        base = slot.host[0]
        self.emit("timed", seq=slot.seq, start_ns=base,
                  host_ns=[v-base for v in slot.host], intervals_ns=times, span_ns=total)
        self.read += 1
        self.free.append(slot)
        return True

    def close(self):
        if self.closed:
            return
        while self.poll():
            pass
        unread = [x.seq for x in self.waiting]
        self.emit("close", groups=self.seq, single_heavy=self.l_seq, attempts=self.attempts,
                  dropped=self.dropped, read=self.read, unread=unread, partial_calls=self.count)
        self.closed = True

    def _begin(self, comm, sizes):
        if self.rank is None:
            self.rank = comm.rank_in_group
            self.emit("config", rank=self.rank, every=self.every, limit=self.limit, pool=POOL,
                      events_per_slot=EVENTS, device=str(self.device.device),
                      request_e=os.getenv("B1_EP_PACK") == "1",
                      request_l=os.getenv("B1_EP_REDUCE") == "1",
                      script_sha=sha256(Path(__file__).read_bytes()).hexdigest())
        _check(self.rank == comm.rank_in_group and 0 <= self.rank < 6, "rank changed")
        self.seq += 1
        single = sum(n >= 32 for n in sizes) == 1
        self.l_seq += int(single)
        self.key = (comm.unique_name, tuple(sizes))
        if (self.seq-1) % self.every or self.attempts >= self.limit:
            return
        self.attempts += 1
        slot = self.free[0] if self.free else None
        meta = dict(seq=self.seq, single_seq=self.l_seq if single else None,
                    step=self.step, dummy=self.dummy, group=comm.unique_name, sizes=list(sizes))
        if slot is None or (slot.warming and not slot.ready()):
            self.dropped += 1
            self.emit("drop", **meta, reason="busy" if slot is None else "bootstrap")
            return
        self.active = self.free.popleft()
        slot.warming = False
        slot.seq = self.seq
        slot.stream = None
        self.emit("begin", **meta, slot=slot.index)

    def _metadata(self, comm, op, x, sizes, output):
        dev = self.device.device
        nc = comm.pynccl_comm
        _check(nc is not None and nc.available and not nc.disabled
               and comm.world_size == nc.world_size == 6
               and self.rank == comm.rank_in_group == nc.rank
               and nc.device == dev, "unexpected PyNccl group")
        if op == "ag":
            detail = _fields(x, sizes[self.rank], dev)
            if self.count == 0:
                self.ag = detail
                self.nccl = nc.nccl_version
            _check(detail == self.ag and len(detail) in (2,3), "AG fields changed")
        else:
            detail = _fields([x], sum(sizes), dev)
            if op == "into":
                _check(_fields([output], sizes[self.rank], dev) == detail
                       and output.is_contiguous(), "caller output changed")
            if self.count == 1:
                self.rs = detail
                self.api = op
            _check(detail == self.rs and self.api == op, "RS contract changed")
        stream = self.device.stream()
        if self.active.stream is None:
            self.active.stream = stream.cuda_stream
        _check(self.active.stream == stream.cuda_stream, "stream changed inside a pass")
        return stream

    def call(self, comm, op, x, sizes, output):
        _check(not self.closed, "call after close")
        if not self.count:
            self._begin(comm, sizes)
        _check((op == "ag") == (self.count%2 == 0) and self.key == (comm.unique_name, tuple(sizes)),
               "unexpected operation order or sizes")
        slot = self.active
        if slot is not None:
            stream = self._metadata(comm, op, x, sizes, output)
            i = 2*self.count
            slot.events[i].record(stream)
            slot.host[i] = time.monotonic_ns()
        result = _delegate(comm, op, x, sizes, output)
        if slot is not None:
            slot.host[i+1] = time.monotonic_ns()
            slot.events[i+1].record(stream)
            _check(self.device.stream().cuda_stream == slot.stream, "stream changed during call")
        self.count += 1
        if self.count == 2*LAYERS:
            if slot is not None:
                self.emit("posted", seq=self.seq, calls=self.count, first_us=slot.host[0]//1000,
                          us=slot.host[-1]//1000, ag=self.ag, rs=self.rs, api=self.api,
                          stream=slot.stream, nccl=self.nccl)
                self.waiting.append(slot)
                self.active = None
            self.count = 0
        return result

_trace = None
_log = None


def _emit(event, **values):
    global _log
    if _log is None:
        path = Path(os.environ["MOE_EVENT_DIR"])/f"ep-timing-{os.getpid()}.jsonl"
        _log = path.open("x", buffering=1)
    _log.write(json.dumps(dict(event=event, **values), separators=(",", ":"),
                          allow_nan=False)+"\n")


def _get():
    global _trace
    if _trace is None:
        _trace = Trace(_Cuda(), _emit, *_options())
    return _trace


def before_forward(dummy_run):
    if _trace is not None or not dummy_run:
        _get().before(dummy_run)


def invoke(comm, op, x, sizes, output=None):
    if not mixed(sizes) or comm.unique_name.partition(":")[0] not in ("dp", "ep"):
        return _delegate(comm, op, x, sizes, output)
    return _get().call(comm, op, x, sizes, output)


def close():
    if _trace is not None and _trace.rank is not None:
        _trace.close()
    if _log is not None and not _log.closed:
        _log.close()
