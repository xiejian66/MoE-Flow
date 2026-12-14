"""Async-only EP6 scheduler for vLLM v0.34.0. No worker-side modifications."""
from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import time
from collections import Counter
from pathlib import Path

import vllm
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from .policy import CHUNKS, SCHEMA, SCHEDULER, TARGET_US, bin_end, choose, read_table, shape


def _us():
    return time.monotonic_ns() // 1000


class _Journal:
    """Single non-blocking producer. Any loss disables further interventions."""

    def __init__(self, directory, header):
        self.failed = False
        self.q = queue.Queue(maxsize=4096)
        self.file = (Path(directory) / f"prefill-{os.getpid()}.jsonl").open(
            "x", encoding="utf8", buffering=1)
        self.file.write(json.dumps(header) + "\n")
        self.thread = threading.Thread(target=self._write, name="prefill-log", daemon=True)
        self.thread.start()

    def _write(self):
        try:
            with self.file:
                while (row := self.q.get()) is not None:
                    self.file.write(json.dumps(row, separators=(",", ":")) + "\n")
        except (OSError, TypeError, ValueError):
            self.failed = True

    def send(self, row):
        try:
            self.q.put_nowait(row)
        except queue.Full:
            self.failed = True

    def close(self):
        if self.thread.is_alive():
            try:
                self.q.put(None, timeout=2)
            except queue.Full:
                self.failed = True
            self.thread.join(timeout=3)


def _profile(s):
    """Bind each cost cell to the original engine, not an unrelated PP2 run."""
    p, cfg, cache = s.parallel_config, s.scheduler_config, s.cache_config
    model = s.vllm_config.model_config
    if not (os.environ.get("MOE_LAYOUT") == "ep6"
            and vllm.__version__.split("+")[0] == "0.34.0"
            and p.data_parallel_size == 6 and p.data_parallel_rank in range(6)
            and p.pipeline_parallel_size == p.tensor_parallel_size == 1
            and p.enable_expert_parallel and p.all2all_backend == "allgather_reducescatter"
            and cfg.enable_chunked_prefill and cfg.async_scheduling
            and cfg.max_num_batched_tokens == s.max_num_scheduled_tokens == 1024
            and cfg.max_num_seqs == 64 and cfg.prefill_schedule_interval == 1
            and s.vllm_config.speculative_config is None and s.lora_config is None
            and s.connector is None and s.ec_connector is None
            and not s.need_mamba_block_aligned_split and not cache.enable_prefix_caching
            and str(model.dtype) in ("torch.bfloat16", "bfloat16")
            and cache.cache_dtype in ("auto", "bfloat16")
            and model.quantization == "compressed-tensors"
            and not any(k.startswith("MOE_S2_") for k in os.environ)):
        raise ValueError("unsupported_engine")
    weights = Path(model.model)
    config, index = [hashlib.sha256((weights / name).read_bytes()).hexdigest()
                     for name in ("config.json", "model.safetensors.index.json")]
    if (config != "eac511a9fd27b6c6176b38306d5bdeebb9cc247af8bda17e6911285d4e210b88"
            or index != "405a93556cabf62fd51b1d9b463a3e210342f48b4ac8ddc26a887c4695c8edcf"):
        raise ValueError("weight_manifest_mismatch")
    return dict(layout="ep6", version=vllm.__version__, config=config, index=index,
                async_scheduling=True, dp=6, tp=1, pp=1, backend=p.all2all_backend,
                dtype=str(model.dtype), kv=cache.cache_dtype, quantization=model.quantization,
                batch=cfg.max_num_batched_tokens, seqs=cfg.max_num_seqs,
                eager=model.enforce_eager, max_len=model.max_model_len,
                threshold=cfg.long_prefill_token_threshold)


class AsyncPrefillScheduler(AsyncScheduler):
    """Use native allocation/queueing/placeholder logic and only narrow one offer."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mode = os.environ.get("B1_PREFILL_MODE", "observe")
        self._rank = self.parallel_config.data_parallel_rank
        self._last = {}
        self._long_progress = {}
        self._tickets = {}
        self._trace = self._current = None
        self._freeze_until = self._serial = self._short_cooldown = 0
        self._counts = Counter()
        self._table = {}
        profile = fallback = digest = None
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        try:
            profile = _profile(self)
            if not visible:
                raise ValueError("missing_devices")
            if self._mode == "active":
                self._table, digest = read_table(os.environ.get("B1_PREFILL_COSTS"),
                                                profile, self._rank, visible)
            elif self._mode not in ("probe", "observe", "off"):
                raise ValueError("unknown_mode")
        except (AttributeError, ValueError, TypeError, OSError, KeyError, OverflowError) as exc:
            fallback = str(exc)
        self._enabled = not fallback and self._mode in ("probe", "active")
        header = dict(kind="config", schema=SCHEMA, scheduler=SCHEDULER,
                      pid=os.getpid(), rank=self._rank, mode=self._mode, profile=profile,
                      visible=visible, fallback=fallback, enabled=self._enabled,
                      target_us=TARGET_US, costs_sha256=digest, created_s=int(time.time()))
        try:
            self._trace = _Journal(os.environ["MOE_EVENT_DIR"], header)
        except (OSError, KeyError, RuntimeError) as exc:
            self._enabled = False
            print(f"B1-P disabled, cannot start journal: {exc}", flush=True)
        if fallback:
            print(f"B1-P native fallback: {fallback}", flush=True)

    def _plan(self, row, throttle):
        if not self._enabled:
            return "native"
        if throttle or row["start_us"] < self._freeze_until:
            return "throttle_or_recovery"
        # More than one prefill competes for the same native row budget. Do
        # not skip a waiting head or move a running chunk behind a new arrival.
        prompts = [r for r in self.running if r.num_computed_tokens < r.num_prompt_tokens]
        if len(prompts) + len(self.waiting) != 1:
            return "no_prompt" if not prompts and not self.waiting else "backlog"
        req = prompts[0] if prompts else self.waiting.peek_request()
        if req.num_preemptions or req.has_encoder_inputs or req.resumable:
            return "replay_or_special"
        n, off = req.num_prompt_tokens, req.num_computed_tokens
        if n > 2048:
            age = row["start_us"] - self._long_progress.setdefault(req.request_id, row["start_us"])
            row["long_age_us"] = age
            if age >= TARGET_US:
                return "long_progress"
        kind = shape(n, off)
        if kind is None:
            return "finish_or_uncovered"
        if kind == "short" and req.max_tokens != 256:
            return "uncovered_output"
        if self.kv_cache_manager.usage >= 0.90:
            return "kv_pressure"
        dec = [r for r in self.running if r.num_computed_tokens >= r.num_prompt_tokens]
        if not dec or any(r.request_id not in self._last for r in dec):
            return "no_decode_clock"
        if kind == "short" and any(r.num_prompt_tokens not in (127, 128)
                                   or r.max_tokens != 256 for r in dec):
            return "uncovered_context"
        # Do not treat an async placeholder as a committed token. Charging
        # elapsed time even for an in-flight decode is deliberately conservative.
        age = row["start_us"] - min(self._last[r.request_id] for r in dec)
        slack = max(TARGET_US - age, 0)
        key = (kind, bin_end(len(dec)))
        row.update(target=req.request_id, shape=kind, decode_max=key[1],
                   active_decoders=len(dec), slack_us=slack,
                   pending_decoders=sum(r.num_output_placeholders > 0 for r in dec))
        if self._mode == "probe":
            slot = (self._counts[key] + self._rank) % 6
            self._counts[key] += 1
            if slot in (1, 4):
                row["budget"] = CHUNKS[kind][slot // 3]
                return "probe_chunk"
            return "probe_full"
        if kind == "short" and self._short_cooldown:
            self._short_cooldown -= 1
            return "short_cooldown"
        row["budget"], reason = choose(self._table, key, slack)
        return reason

    def schedule(self, throttle_prefills=False):
        if self._mode == "off" or self._trace is None or self._trace.failed:
            return super().schedule(throttle_prefills)
        start = _us()
        row = dict(kind="step", start_us=start, budget=None, offered=None, hit=False)
        row["decision"] = self._plan(row, throttle_prefills)
        self._current = row
        try:
            out = super().schedule(throttle_prefills)
        finally:
            self._current = None
        if out.num_scheduled_tokens:
            self._serial += 1
            row.update(step=self._serial, scheduler_us=_us() - start)
            self._tickets[id(out)] = row
        return out

    def _reserve_prefill_lookahead(self, request, num_computed_tokens, num_new_tokens):
        row = self._current
        if row and request.request_id == row.get("target"):
            row["offered"] = num_new_tokens
            cap = row["budget"]
            remaining = request.num_prompt_tokens - num_computed_tokens
            if cap is not None and cap < num_new_tokens <= remaining:
                num_new_tokens = cap
        return super()._reserve_prefill_lookahead(request, num_computed_tokens, num_new_tokens)

    def _update_after_schedule(self, scheduler_output):
        # This is the last point where offsets have not yet been incremented.
        out, row = scheduler_output, self._current
        for rid in (out.finished_req_ids or ()):
            self._last.pop(rid, None)
            self._long_progress.pop(rid, None)
        if out.preempted_req_ids:
            self._freeze_until = _us() + TARGET_US
            for rid in out.preempted_req_ids:
                self._last.pop(rid, None)
                self._long_progress.pop(rid, None)
        if row is not None and out.num_scheduled_tokens:
            progress = []
            for rid, count in out.num_scheduled_tokens.items():
                req = self.requests[rid]
                offset, total = req.num_computed_tokens, req.num_prompt_tokens
                n = min(count, max(0, total - offset))
                if not n:
                    continue
                progress.append((rid, offset, n, total))
                if total > 2048:
                    if offset + n < total:
                        self._long_progress[rid] = _us()
                    else:
                        self._long_progress.pop(rid, None)
                if (rid == row.get("target") and n == row["budget"]
                        and n < row["offered"] and offset + n < total):
                    row["hit"] = True
                    if self._mode == "active" and row["shape"] == "short":
                        self._short_cooldown = 2
            pre = sum(x[2] for x in progress)
            row.update(prompt_progress=progress, prefill_rows=pre,
                       decode_rows=sum(out.num_scheduled_tokens.values()) - pre,
                       preemptions=len(out.preempted_req_ids or ()), waiting=len(self.waiting))
        # Preserve AsyncScheduler's placeholder and next_decode_eligible_step updates.
        return super()._update_after_schedule(out)

    def update_from_output(self, scheduler_output, model_runner_output):
        row = self._tickets.pop(id(scheduler_output), None)
        groups = super().update_from_output(scheduler_output, model_runner_output)
        if row is None:
            return groups
        end = _us()
        gaps = []
        for batch in groups.values():
            for output in batch.outputs:
                rid = output.request_id
                if output.new_token_ids and rid in self._last:
                    gaps.append(end - self._last[rid])
                if output.finish_reason is not None or rid not in self.requests:
                    self._last.pop(rid, None)
                    self._long_progress.pop(rid, None)
                elif output.new_token_ids:
                    self._last[rid] = end
        row.update(end_us=end, gap_us=max(gaps, default=None), timed_decoders=len(gaps))
        self._trace.send(row)
        return groups

    def shutdown(self):
        try:
            return super().shutdown()
        finally:
            if self._trace:
                self._trace.close()
