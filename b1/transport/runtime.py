"""Installed only after vLLM has initialized groups and captured its graphs."""
import atexit
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from .metrics import Metrics, WaitAll
from .protocol import (KEYS, MAX_ROWS, NATIVE_STEPS, WIDTH, Negotiation,
                       check_batch, choose, pack, unpack)


def tensor_bytes(values, device):
    return sum(t.numel() * t.element_size() for t in values.values()
               if isinstance(t, torch.Tensor) and t.device.type == device.type)


class ReceiveRing:
    """Private staging, distinct from the model's stable CUDA graph inputs."""
    def __init__(self, runner, capacity, device):
        self.data = torch.empty((2, 2, capacity, WIDTH), dtype=torch.bfloat16,
                                device=device)
        self.events = [None, None]
        self.current = None
        self.device = device
        self.runner = runner
        self.prepare = runner.prepare_inputs
        self.execute = runner.execute_model

    def install(self):
        self.runner.prepare_inputs = self.prepare_inputs
        self.runner.execute_model = self.execute_model

    def acquire(self, step, packet):
        if self.current is not None:
            raise RuntimeError("previous PP receive not consumed")
        key = step % 2
        if self.events[key] is not None:
            torch.cuda.current_stream(self.device).wait_event(self.events[key])
        self.current = (key, packet)
        self.checked = False
        rows, sent, _ = packet
        slot = self.data[key]
        outputs = {k: slot[i, :rows] for i, k in enumerate(KEYS)}
        views = [v[:sent] for v in outputs.values()] if rows != sent else list(outputs.values())
        post = [lambda: slot[:, sent:rows].zero_()] if sent < rows else []
        return outputs, views, post

    def prepare_inputs(self, *args, **kwargs):
        batch = self.prepare(*args, **kwargs)
        if self.current is not None:
            check_batch(batch, self.current[1])
            self.checked = True
        return batch

    def execute_model(self, *args, **kwargs):
        result = self.execute(*args, **kwargs)
        if self.current is not None:
            if not self.checked:
                raise RuntimeError("unexpected PP runner path, input not validated")
            key, _ = self.current
            if self.device.type == "cuda":
                if self.events[key] is None:
                    self.events[key] = torch.cuda.Event()
                self.events[key].record(torch.cuda.current_stream(self.device))
            self.current = None
        return result


class Edge:
    """One instance per rank of the only PP2 group; owner is the worker loop."""
    def __init__(self, group, runner, mode, metrics, store, retained_cls):
        self.group, self.runner, self.mode = group, runner, mode
        self.sender = group.is_first_rank
        self.metrics = metrics
        self.trace = metrics.out is not None
        self.native_send, self.native_recv = group.isend_tensor_dict, group.irecv_tensor_dict
        self.device = torch.device(runner.device)
        self.retained_cls = retained_cls
        self.step = 0
        self.neg = None
        self.ring = None
        self.capacity = min(MAX_ROWS, int(runner.max_num_tokens))
        if mode != "trace":
            if not self.sender:
                self.ring = ReceiveRing(runner, self.capacity, self.device)
                self.header = torch.empty(1, dtype=torch.int64, device="cpu")
            self.neg = Negotiation(store, group.ranks, mode, self.capacity, self.sender)

    def install(self):
        if self.trace:
            # Defer file writes until the outer send/recv returns.
            name = "isend_object" if self.sender else "recv_object"
            original = getattr(self.group, name)

            def native_metadata(*args, **kwargs):
                start = time.monotonic_ns()
                result = original(*args, **kwargs)
                self.add_metadata(start, getattr(result, "_retained", ()), 2)
                return result

            setattr(self.group, name, native_metadata)
        if self.sender:
            self.group.isend_tensor_dict = self.send
        else:
            self.group.irecv_tensor_dict = self.recv
            if self.ring:
                self.ring.install()
        self.metrics.watch_feedback(self.runner.pp_handler, self.sender)
        self.metrics.write(active=self.neg is None, capacity=self.capacity,
                           reason="negotiating" if self.neg else "native_trace")

    def add_metadata(self, start, buffers, messages):
        info = self.detail
        info["metadata_host_us"] += (time.monotonic_ns() - start) / 1000
        info["metadata_messages"] += messages
        if self.sender:
            info["metadata_bytes"] += sum(t.numel() * t.element_size() for t in buffers)

    def start(self):
        self.detail = dict(metadata_host_us=0.0, metadata_messages=0,
                           metadata_bytes=0 if self.sender else None)
        return time.monotonic_ns()

    def note(self, rows, sent, tensors, reason, header, begin):
        if self.neg and self.step == NATIVE_STEPS:
            self.metrics.record.update(active=self.neg.active, reason=self.neg.reason)
        if self.trace:
            hidden = tensors.get("hidden_states")
            physical = (int(hidden.shape[0]) if isinstance(hidden, torch.Tensor)
                        and hidden.ndim else None)
            # Native TP1 receives are flattened until the deferred all_gather
            # callback reshapes them. Reading the shape must not force the wait.
            if (not self.sender and not rows and physical and hidden.ndim == 1
                    and physical % WIDTH == 0):
                physical //= WIDTH
            self.detail["physical"] = physical
        self.metrics.count(self.step, rows, sent, 0 if rows else tensor_bytes(tensors, self.device),
                           reason, header, begin, self.detail if self.trace else None)

    def send(self, tensor_dict, dst=None, all_gather_group=None, all_gather_tensors=None):
        begin = self.start() if self.trace else None
        self.step += 1
        step, group = self.step, self.group
        rows = sent = crc = 0
        reason = None
        header = False
        if self.neg:
            if step <= NATIVE_STEPS:
                self.neg.before_send(step)
                reason = "startup"
            elif not self.neg.active:
                reason = self.neg.reason
            else:
                header = True
                if (dst not in (None, 1) or all_gather_tensors is not None
                        or getattr(all_gather_group, "world_size", 1) != 1):
                    raise RuntimeError("unexpected PP2 send call signature")
                state = self.runner.execute_model_state
                rows, sent, crc, reason = choose(
                    tensor_dict, getattr(state, "input_batch", None), self.capacity,
                    self.mode, torch.bfloat16, self.device)
                start = time.monotonic_ns() if self.trace else None
                word = torch.tensor([pack(step, rows, sent, crc)], dtype=torch.int64,
                                    device="cpu")
                peer = group.ranks[1]
                if rows:
                    group._reap_completed_isends()
                    metadata = dist.isend(word, dst=peer, group=group.cpu_group)
                    if self.trace:
                        self.add_metadata(start, (word,), 1)
                    handles = [self.retained_cls([metadata], (word,))]
                    sources = []
                    for key in KEYS:
                        tensor = tensor_dict[key]
                        if sent != rows:
                            tensor = tensor[:sent]
                        work = dist.isend(tensor, dst=peer, group=group.device_group)
                        if tensor.is_cuda:
                            tensor.record_stream(torch.cuda.current_stream(self.device))
                        handles.append(work)
                        sources.append(tensor)
                    # Match vLLM ownership exactly. The worker waits handles[1:].
                    group._pending_isends.append((handles, sources))
                else:
                    # Exceptional path only. Retire this CPU word before handing
                    # both the metadata and all payloads back to native vLLM.
                    dist.send(word, dst=peer, group=group.cpu_group)
                    if self.trace:
                        self.add_metadata(start, (word,), 1)
        if not rows:
            handles = self.native_send(tensor_dict, dst=dst,
                                       all_gather_group=all_gather_group,
                                       all_gather_tensors=all_gather_tensors)
            if self.neg and len(handles) == 1:
                # All payloads were empty. vLLM drops metadata-only FIFO
                # entries without waiting, so own the Gloo buffers until done.
                handles[0].wait()
        self.note(rows, sent, tensor_dict, reason, header, begin)
        if self.trace and len(handles) > 1:
            return [handles[0], WaitAll(handles[1:], self.metrics, "send_drain", step)]
        return handles

    def recv(self, src=None, all_gather_group=None, all_gather_tensors=None):
        begin = self.start() if self.trace else None
        self.step += 1
        step, group = self.step, self.group
        rows = sent = 0
        reason = None
        header = False
        if self.neg:
            if step <= NATIVE_STEPS:
                reason = "startup"
            elif not self.neg.active:
                reason = self.neg.reason
            else:
                header = True
                if (src not in (None, 0) or all_gather_tensors is not None
                        or getattr(all_gather_group, "world_size", 1) != 1):
                    raise RuntimeError("unexpected PP2 receive call signature")
                peer = group.ranks[0]
                start = time.monotonic_ns() if self.trace else None
                dist.recv(self.header, src=peer, group=group.cpu_group)
                packet = unpack(self.header.item(), step, self.capacity, self.mode)
                if self.trace:
                    self.add_metadata(start, (), 1)
                rows, sent, _ = packet
                if rows:
                    tensors, views, post = self.ring.acquire(step, packet)
                    works = [dist.irecv(view, src=peer, group=group.device_group)
                             for view in views]
                else:
                    reason = "peer_native"
        if not rows:
            tensors, works, post = self.native_recv(
                src=src, all_gather_group=all_gather_group,
                all_gather_tensors=all_gather_tensors)
            if self.neg and step <= NATIVE_STEPS:
                self.neg.after_recv(step)
        self.note(rows, sent, tensors, reason, header, begin)
        if self.trace and works:
            works = [WaitAll(works, self.metrics, "recv_consume", step)]
        return tensors, works, post


def unsupported(worker, group, tp, version):
    if version.split("+")[0] != "0.34.0":
        return "vllm_version"
    if (group.world_size != 2 or tp.world_size != 1
            or group.use_cpu_custom_send_recv
            or not hasattr(group, "_pending_isends")
            or not hasattr(group, "_reap_completed_isends")):
        return "group"
    if (dist.get_backend(group.cpu_group) != "gloo"
            or dist.get_backend(group.device_group) != "nccl"):
        return "backend"
    cfg = worker.vllm_config
    parallel = cfg.parallel_config
    if (parallel.distributed_executor_backend != "mp" or parallel.data_parallel_size != 1
            or cfg.speculative_config is not None or cfg.model_config.dtype != torch.bfloat16
            or cfg.model_config.get_hidden_size() != WIDTH):
        return "model_config"
    if (os.environ.get("MOE_PP_MODE") != "native"
            or any(os.getenv(k) for k in ("MOE_PP_TRACE_DIR", "MOE_PP_SAMPLE_DIR", "MOE_PP_ROUTE_REQUEST"))
            or (os.getenv("MOE_PP_STAGE_DIR") and os.getenv("B1_PP_TRANSPORT")!="trace")):
        return "other_worker_hooks"
    runner = worker.model_runner
    if (torch.device(runner.device).type != "cuda" or runner.pp_handler is None
            or type(runner).__module__ != "vllm.v1.worker.gpu.model_runner"):
        return "runner"
    return None


def attach(worker, group, tp):
    import vllm
    from vllm.distributed import parallel_state
    mode = os.environ["B1_PP_TRANSPORT"]
    directory = os.getenv("B1_TRANSPORT_DIR") or Path(os.environ["MOE_EVENT_DIR"]) / "transport"
    trace = mode == "trace" or os.getenv("B1_TRANSPORT_TRACE") == "1"
    metrics = Metrics(group.rank_in_group, mode, directory, trace)
    atexit.register(metrics.write)
    reason = unsupported(worker, group, tp, vllm.__version__)
    retained = getattr(parallel_state, "_RetainedHandle", None)
    get_store = getattr(dist.distributed_c10d, "_get_default_store", None)
    if reason or not retained or not get_store:
        metrics.write(reason=reason or "missing_runtime_api")
        return
    factory = Edge
    if mode in ("deferred", "deferred_valid"):
        from .deferred import DeferredEdge, compatible
        if not group.is_first_rank:
            try:
                from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors
                supported = compatible(AsyncIntermediateTensors)
            except Exception:
                supported = False
            if not supported:
                metrics.write(reason="no_lazy_pp_consumer")
                return
        factory = DeferredEdge
    try:
        edge = factory(group, worker.model_runner, mode, metrics, get_store(), retained)
    except torch.cuda.OutOfMemoryError:
        metrics.write(reason="no_staging_memory")
        return
    edge.install()
