"""Sparse activation records. Optional per-call timing for diagnostic runs."""
from collections import Counter, deque
import json
import os
from pathlib import Path
import time
from .protocol import ROW_BYTES


class Metrics:
    def __init__(self, rank, mode, directory, trace=False):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self.path = path / f"pp-{rank}.json"
        self.record = dict(schema=1, rank=rank, mode=mode, pid=os.getpid(),
                           active=False, reason="startup", steps=0, hits=0,
                           trimmed_steps=0, saved_bytes=0, wire_bytes=0,
                           header_bytes=0, fallback=Counter(), trace=trace,
                           last_hit_us=0, last_trim_us=0)
        self.events = deque()
        self.out = ((path / f"pp-{rank}-{os.getpid()}.jsonl").open("x", buffering=1)
                    if trace else None)

    def write(self, **fields):
        self.record.update(fields)
        tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.record, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def count(self, step, rows, sent, native_bytes, reason, header, begin, details=None):
        rec = self.record
        rec["steps"] = step
        rec["header_bytes"] += 8 * int(header)
        size = sent * ROW_BYTES if rows else native_bytes
        rec["wire_bytes"] += size
        first = False
        if rows:
            rec["hits"] += 1
            rec["last_hit_us"] = time.monotonic_ns() // 1000
            first = rec["hits"] == 1
            if rows > sent:
                rec["last_trim_us"] = rec["last_hit_us"]
                rec["trimmed_steps"] += 1
                first |= rec["trimmed_steps"] == 1
                rec["saved_bytes"] += (rows - sent) * ROW_BYTES
        elif reason:
            rec["fallback"][reason] += 1
        if self.out:
            self.emit("forward_call", step, begin, rows=rows, sent=sent,
                      wire_bytes=size, reason=reason, header=header, **(details or {}))
        if first or step <= 4 or step % 256 == 0:
            self.write()

    def emit(self, kind, step, begin, **details):
        end = time.monotonic_ns()
        fields = dict(kind=kind, step=step, begin_ns=begin, host_us=(end-begin)/1000,
                      **details)
        self.out.write(json.dumps(fields) + "\n")
        while self.events and self.events[0][1].query():
            start, stop, kind, seq = self.events.popleft()
            self.out.write(json.dumps(dict(kind=kind, step=seq,
                                           stream_ms=start.elapsed_time(stop))) + "\n")

    def timed(self, kind, step, fn, stream):
        import torch
        if len(self.events) >= 2048:
            raise RuntimeError("B1 trace queue full, discard this diagnostic run")
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record(stream)
        begin = time.monotonic_ns()
        result = fn()
        end = time.monotonic_ns()
        stop.record(stream)
        self.events.append((start, stop, kind, step))
        self.emit(kind + "_host", step, begin, call_us=(end-begin)/1000,
                  consumed=(result is not None) if kind == "feedback_consume" else None)
        return result

    def watch_feedback(self, handler, sender):
        if not self.out or handler is None:
            return
        if sender:
            consume = handler.get_prev_sampled_outputs
            receive = handler.receive
            by_slot = {}

            def receive_feedback(*args, **kwargs):
                begin = time.monotonic_ns()
                result = receive(*args, **kwargs)
                slot = handler.queue[-1] if handler.queue else None
                if slot is not None:
                    by_slot[id(slot)] = self.record["steps"]
                self.emit("feedback_recv", self.record["steps"], begin, sent=slot is not None)
                return result

            def get_prev():
                slot = handler.queue[0] if handler.queue else None
                if slot is None:
                    return consume()
                source = by_slot.pop(id(slot), None)
                return self.timed("feedback_consume", source, consume, handler.main_stream)

            handler.receive = receive_feedback
            handler.get_prev_sampled_outputs = get_prev
        else:
            broadcast = handler.broadcast

            def send_feedback(*args, **kwargs):
                begin = time.monotonic_ns()
                result = broadcast(*args, **kwargs)
                self.emit("feedback_submit", self.record["steps"], begin,
                          sent=handler.sampled_tokens_broadcast)
                return result

            handler.broadcast = send_feedback


class WaitAll:
    """Only passed to Worker. Native retention FIFO still owns the original works."""
    def __init__(self, works, metrics, kind, step):
        self.works, self.metrics, self.kind, self.step = works, metrics, kind, step

    def wait(self):
        import torch
        def drain():
            for work in self.works:
                work.wait()
        self.metrics.timed(self.kind, self.step, drain, torch.cuda.current_stream())
