"""Optional PP2 same-turn asynchronous control word. No lookahead traffic."""
import time

import torch.distributed as dist

from .metrics import WaitAll
from .protocol import NATIVE_STEPS, unpack
from .runtime import Edge

WIRE = {"deferred": "fixed", "deferred_valid": "valid"}


def compatible(consumer):
    """Check the actual lazy dictionary contract before offering a new wire mode."""
    out, calls = {}, []

    class Probe:
        def wait(self):
            calls.append("wait")
            out["token"] = 1

    sample = consumer(out, comm_handles=[Probe()], comm_postprocess=[lambda: calls.append("post")])
    return (not calls and sample.tensors is out and sample.tensors.get("token") == 1
            and calls == ["wait", "post"])


class PendingHeader:
    def __init__(self, edge, src, tp, begin):
        self.edge, self.src, self.tp = edge, src, tp
        self.step, self.begin = edge.step, begin
        self.out = {}
        self.state = "posted"
        self.header_work = dist.irecv(edge.header, src=edge.group.ranks[0], group=edge.group.cpu_group)
        if edge.trace:
            self.posted_ns = time.monotonic_ns()

    def resolve(self):
        e = self.edge
        if self.state != "posted" or e.step != self.step or e.pending is not self:
            raise RuntimeError("unexpected deferred header state")
        self.state = "resolving"
        if e.trace:
            wait_begin = time.monotonic_ns()
        self.header_work.wait()
        packet = unpack(e.header.item(), self.step, e.capacity, e.mode)
        if e.trace:
            end = time.monotonic_ns()
            post_us = (self.posted_ns-self.begin)/1000
            wait_us = (end-wait_begin)/1000
            e.detail.update(header_post_us=post_us, header_wait_us=wait_us,
                            header_inflight_cpu_us=(wait_begin-self.posted_ns)/1000,
                            metadata_host_us=post_us+wait_us, metadata_messages=1)
        rows, sent, _ = packet
        if rows:
            tensors, views, post = e.ring.acquire(self.step, packet)
            works = [dist.irecv(v, src=e.group.ranks[0], group=e.group.device_group) for v in views]
        else:
            # There may be further CPU messages for this step. Nothing from the
            # next step is posted until this dictionary has been fully consumed.
            tensors, works, post = e.native_recv(src=self.src, all_gather_group=self.tp,
                                                 all_gather_tensors=None)
        self.tensors = tensors
        self.works, self.post = works, post
        if e.trace and works:
            self.works = [WaitAll(works, e.metrics, "recv_consume", self.step)]
        e.note(rows, sent, tensors, None if rows else "peer_native", True, self.begin)
        self.state = "ready"

    def wait(self):
        if self.state == "done":
            return
        e = self.edge
        if self.state != "ready" or e.pending is not self or e.step != self.step:
            raise RuntimeError("consume before input preparation or stale PP step")
        if e.ring.current is not None and not e.ring.checked:
            raise RuntimeError("unvalidated deferred PP input")
        self.state = "consuming"
        for work in self.works:
            work.wait()
        for callback in self.post:
            callback()
        # Native TP1 callbacks may *replace* flattened dictionary entries.
        # Publish to the very same dictionary AsyncIntermediateTensors owns.
        self.out.update(self.tensors)
        e.metrics.record["deferred_done"] += 1
        self.state = "done"
        e.pending = None


class DeferredEdge(Edge):
    def __init__(self, group, runner, mode, metrics, store, retained_cls):
        # Negotiate with the distinct mode. Payload validation stays identical
        # to the selected C/Cvalid wire semantics on both ranks.
        super().__init__(group, runner, mode, metrics, store, retained_cls)
        self.mode = WIRE[mode]
        self.pending = None
        if not self.sender:
            self.metrics.record.update(deferred_done=0)
            self.prepare, self.execute = self.ring.prepare, self.ring.execute
            self.ring.prepare = self._prepare
            self.ring.execute = self._execute

    def recv(self, src=None, all_gather_group=None, all_gather_tensors=None):
        if self.pending is not None or self.ring.current is not None:
            raise RuntimeError("previous deferred PP receive not consumed")
        if self.step < NATIVE_STEPS or not self.neg.active:
            return super().recv(src, all_gather_group, all_gather_tensors)
        if (src not in (None, 0) or all_gather_tensors is not None
                or getattr(all_gather_group, "world_size", 1) != 1):
            raise RuntimeError("unexpected deferred PP receive signature")
        begin = self.start() if self.trace else None
        self.step += 1
        self.pending = PendingHeader(self, src, all_gather_group, begin)
        return self.pending.out, [self.pending], []

    def _prepare(self, *args, **kwargs):
        batch = self.prepare(*args, **kwargs)
        if self.pending is not None:
            self.pending.resolve()
        # ReceiveRing.prepare_inputs checks the batch and ordered prefix before
        # any tensor can be read. ReceiveRing.execute_model retains slot fences.
        return batch

    def _execute(self, *args, **kwargs):
        result = self.execute(*args, **kwargs)
        if self.pending is not None:
            raise RuntimeError("unconsumed deferred PP header")
        return result
