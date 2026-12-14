"""Offline contract tests and optional execution of the archived scheduling loop."""
from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from prefill import audit, fit, policy

HERE = Path(__file__).resolve().parent
SOURCE = Path(os.getenv("B1_VLLM_SOURCE",
                        Path.home() / "moe-client/learning-1212/sources/vllm"))


def _load(native):
    spec = importlib.util.spec_from_file_location("prefill._cpu_scheduler", HERE / "scheduler.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {
        "vllm": NS(__version__="0.34.0"),
        "vllm.v1.core.sched.async_scheduler": NS(AsyncScheduler=native),
    }):
        spec.loader.exec_module(module)
    return module


class Waiting(list):
    def peek_request(self):
        return self[0]

    def pop_request(self):
        return self.pop(0)


class Request:
    def __init__(self, rid, length, offset=0, output=0):
        self.request_id = rid
        self.num_prompt_tokens = length
        self.num_computed_tokens = offset
        self.num_tokens = self.num_tokens_with_spec = length + output
        self.num_output_placeholders = self.next_decode_eligible_step = 0
        self.num_in_flight_tokens = self.num_preemptions = self.num_stale_output_tokens = 0
        self.max_tokens, self.spec_token_ids = 256, []
        self.status = "running" if offset else "waiting"
        self.resumable = self.use_structured_output = self.has_encoder_inputs = False
        self.is_prefill_chunk = offset < length
        self.prefill_stats = self.prefill_token_ids = None


class Native:
    def __init__(self):
        self.parallel_config = NS(data_parallel_rank=1)
        self.running = [Request("d", 128, 128, 1)]
        self.waiting = Waiting([Request("q", 127)])
        self.requests = {r.request_id: r for r in self.running + self.waiting}
        self.kv_cache_manager = Mock(usage=.1)

    def update_from_output(self, scheduler_output, model_runner_output):
        return model_runner_output

    def _reserve_prefill_lookahead(self, request, num_computed_tokens, num_new_tokens):
        return num_new_tokens

    def _update_after_schedule(self, out):
        pass

    def shutdown(self):
        pass


def pair(peak, service):
    return tuple(dict(n=25, peak_us=peak, service_us=service) for _ in range(2))


class PolicyTests(unittest.TestCase):
    def test_deadline_and_guards(self):
        key = ("short", 8)
        table = {key: {0: pair(99_000, 125_000), 96: pair(90_000, 150_000),
                       80: pair(80_000, 160_000)}}
        for left, cap in ((100_000, None), (96_000, 96), (81_000, 80), (10, None)):
            self.assertEqual(policy.choose(table, key, left)[0], cap)
        table[key][96][1]["service_us"] = 180_000
        table[key][80][1]["peak_us"] = 110_000
        self.assertIsNone(policy.choose(table, key, 97_000)[0])
        self.assertIsNone(policy.choose(table, ("long", 8), 90_000)[0])
        self.assertIsNone(policy.shape(127, 80))
        self.assertIsNone(policy.shape(512, 0))

    def make(self, mode="probe", native=Native, **extra):
        mod = _load(native)
        directory = self.enter_temp()
        with patch.dict(os.environ, dict(MOE_EVENT_DIR=str(directory), B1_PREFILL_MODE=mode,
                                         CUDA_VISIBLE_DEVICES="cpu-fake", **extra), clear=True), \
                patch.object(mod, "_profile", return_value={"layout": "ep6"}):
            scheduler = mod.AsyncPrefillScheduler()
        scheduler._last["d"] = mod._us()
        self.addCleanup(scheduler.shutdown)
        return scheduler

    def enter_temp(self):
        temp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        return Path(temp.name)

    def test_backlog_kv_cancellation_and_fallback(self):
        s = self.make()
        row = dict(start_us=s._last["d"], budget=None)
        self.assertEqual(s._plan(row, True), "throttle_or_recovery")
        s.waiting.append(Request("other", 128))
        self.assertEqual(s._plan(row, False), "backlog")
        s.waiting.pop()
        s.kv_cache_manager.usage = .97
        self.assertEqual(s._plan(row, False), "kv_pressure")
        s.kv_cache_manager.usage = .2
        s.waiting[0].num_preemptions = 1
        self.assertEqual(s._plan(row, False), "replay_or_special")
        s._long_progress["q"] = 1
        s._update_after_schedule(NS(finished_req_ids={"q"}, preempted_req_ids={"d"}))
        self.assertFalse(s._last or s._long_progress)
        self.assertFalse(self.make("active")._enabled)

    def test_long_positive_progress_and_untouched_decode(self):
        s = self.make()
        req = s.waiting[0] = Request("long", 4096)
        row = dict(start_us=s._last["d"], budget=None)
        self.assertEqual(s._plan(row, False), "probe_chunk")
        s._current = row
        self.assertEqual(s._reserve_prefill_lookahead(req, 0, 1023), 512)
        self.assertEqual(s._reserve_prefill_lookahead(req, 0, 119), 119)
        self.assertEqual(s._reserve_prefill_lookahead(s.running[0], 128, 1), 1)
        self.assertEqual(s._plan(dict(start_us=row["start_us"] + 100_001), False),
                         "long_progress")

    def test_active_bounded_frequency_and_special_requests(self):
        s = self.make()
        s._mode = "active"
        s._table = {("short", 1): {0: pair(110_000, 125_000), 96: pair(85_000, 159_000)}}
        row = dict(start_us=s._last["d"], budget=None)
        self.assertEqual(s._plan(row, False), "deadline")
        s._current = row
        self.assertEqual(s._reserve_prefill_lookahead(s.waiting[0], 0, 127), 96)
        s._update_after_schedule(NS(finished_req_ids=set(), preempted_req_ids=set(),
                                    num_scheduled_tokens={"d": 1, "q": 96}))
        self.assertTrue(row["hit"])
        self.assertEqual([s._plan(row, False) for _ in range(3)],
                         ["short_cooldown", "short_cooldown", "deadline"])
        s.waiting[0].max_tokens = 512
        self.assertEqual(s._plan(row, False), "uncovered_output")

    def test_engine_rejects_other_layout(self):
        with patch.dict(os.environ, {"MOE_LAYOUT": "pp2"}), self.assertRaises(ValueError):
            _load(Native)._profile(NS(parallel_config=None, scheduler_config=None,
                                      cache_config=None, vllm_config=NS(model_config=None)))

    @unittest.skipUnless((SOURCE.parent / "w4/config.json").is_file(), "no archived W4 manifest")
    def test_local_weight_manifest(self):
        cfg = NS(max_num_batched_tokens=1024, max_num_seqs=64, async_scheduling=True,
                 prefill_schedule_interval=1, enable_chunked_prefill=True,
                 long_prefill_token_threshold=0)
        p = NS(data_parallel_size=6, data_parallel_rank=1, pipeline_parallel_size=1,
               tensor_parallel_size=1, enable_expert_parallel=True,
               all2all_backend="allgather_reducescatter")
        m = NS(dtype="torch.bfloat16", quantization="compressed-tensors",
               enforce_eager=False, max_model_len=8192, model=str(SOURCE.parent / "w4"))
        s = NS(vllm_config=NS(model_config=m, speculative_config=None), parallel_config=p,
               cache_config=NS(enable_prefix_caching=False, cache_dtype="auto"),
               scheduler_config=cfg, max_num_scheduled_tokens=1024,
               lora_config=None, connector=None, ec_connector=None,
               need_mamba_block_aligned_split=False)
        profile = _load(Native)._profile
        with patch.dict(os.environ, {"MOE_LAYOUT": "ep6"}, clear=True):
            self.assertEqual(profile(s)["dp"], 6)
            s.vllm_config.speculative_config = NS()
            with self.assertRaises(ValueError):
                profile(s)

    def test_six_ranks_fit_audit_and_tamper(self):
        directory = self.enter_temp()
        for rank in range(6):
            synthetic(directory, rank)
        result = audit.summarize(directory)
        self.assertEqual(result["hit_steps"], 120)
        self.assertEqual(result["resumed_hits"], 120)
        self.assertEqual(result["short_both_steps_p95_us"], 160_000)
        self.assertEqual(result["short_callback_interval_p95_us"], 37_000)
        costs = fit.fit(directory)
        self.assertEqual(len(costs["cells"]), 3)
        path = directory / "table.json"
        path.write_text(json.dumps(costs))
        s = self.make("active", B1_PREFILL_COSTS=str(path))
        self.assertTrue(s._enabled)
        self.assertEqual(policy.choose(s._table, ("short", 8), 100_000)[0], 96)
        self.assertEqual(policy.choose(s._table, ("short", 8), 85_000)[0], 80)
        with self.assertRaises(ValueError):
            policy.read_table(path, costs["profile"], 1, "wrong")
        costs["created_s"] -= 86_402
        path.write_text(json.dumps(costs))
        self.assertFalse(self.make("active", B1_PREFILL_COSTS=str(path))._enabled)
        (directory / "steps-2.jsonl").write_text("")
        with self.assertRaises(ValueError):
            audit.summarize(directory)

    @unittest.skipUnless((SOURCE / "v1/core/sched/scheduler.py").is_file(),
                         "archived scheduler source unavailable")
    def test_archived_vllm_schedule_waiting_running_and_async(self):
        native = archived_loop()
        s = self.make(native=native)
        first = s.schedule(False)
        self.assertEqual(first.num_scheduled_tokens, {"d": 1, "q": 96})
        self.assertEqual(s.requests["q"].num_output_placeholders, 0)
        second = s.schedule(False)
        self.assertEqual(second.num_scheduled_tokens, {"d": 1, "q": 31})
        self.assertEqual(s.requests["q"].num_output_placeholders, 1)
        self.assertEqual(s.requests["d"].num_output_placeholders, 2)
        self.assertEqual(s._tickets[id(first)]["prompt_progress"], [("q", 0, 96, 127)])
        self.assertEqual(s._tickets[id(second)]["prompt_progress"], [("q", 96, 31, 127)])
        self.assertTrue(s._tickets[id(first)]["hit"])
        self.assertFalse(s._tickets[id(second)]["hit"])
        d = NS(request_id="d", new_token_ids=[1], finish_reason=None)
        q = NS(request_id="q", new_token_ids=[2], finish_reason=None)
        s.update_from_output(first, {0: NS(outputs=[d])})
        s.update_from_output(second, {0: NS(outputs=[d, q])})
        self.assertFalse(s._tickets)
        self.assertIn("q", s._last)
        for mode in ("off", "observe", "active"):
            unchanged = self.make(mode, native)
            self.assertEqual(unchanged.schedule(False).num_scheduled_tokens, {"d": 1, "q": 127})
        # Fit synthetic CPU observations, load the file through the actual
        # active initializer, then exercise both native scheduler loops.
        tmp = self.enter_temp()
        for rank in range(6):
            synthetic(tmp, rank)
        costs = tmp / "cpu.json"
        costs.write_text(json.dumps(fit.fit(tmp)))
        active = self.make("active", native, B1_PREFILL_COSTS=str(costs))
        for i in range(5):
            req = Request(f"d{i}", 128, 128, 1)
            active.running.append(req)
            active.requests[req.request_id] = req
        with patch.dict(active.schedule.__func__.__globals__, {"_us": lambda: 1_000_000}):
            active._last = {d.request_id: 999_900 for d in active.running}
            a = active.schedule(False)
            b = active.schedule(False)
        self.assertEqual([a.num_scheduled_tokens["q"], b.num_scheduled_tokens["q"]], [96, 31])
        self.assertEqual(active._tickets[id(a)]["decision"], "deadline")
        self.assertEqual(active._tickets[id(a)]["decode_rows"], 6)
        fail = self.make(native=native)
        fail.kv_cache_manager.allocate_slots.side_effect = [Mock(), None]
        no_slot = fail.schedule(False)
        self.assertEqual(no_slot.num_scheduled_tokens, {"d": 1})
        self.assertFalse(fail._tickets[id(no_slot)]["hit"])
        self.assertEqual(fail.waiting[0].num_computed_tokens, 0)
        fail.kv_cache_manager.allocate_slots.side_effect = None
        self.assertEqual(fail.schedule(False).num_scheduled_tokens["q"], 127)
        long = self.make(native=native)
        long.requests["q"] = long.waiting[0] = Request("q", 4096)
        offsets = []
        while long.requests["q"].num_computed_tokens < 4096:
            out = long.schedule(False)
            self.assertEqual(out.num_scheduled_tokens["d"], 1)
            offsets.append(out.num_scheduled_tokens["q"])
            self.assertGreaterEqual(offsets[-1], 1)
            self.assertLessEqual(len(offsets), 16)
        self.assertEqual(offsets[0], 512)
        self.assertEqual(sum(offsets), 4096)


def archived_loop():
    """Run unmodified archived Python methods. No torch/vLLM imports or GPU."""
    class Fixture(Native):
        def __init__(self):
            super().__init__()
            self.current_step = self.num_executed_steps = self.num_waiting_for_streaming_input = 0
            self.num_lookahead_tokens = self.num_prefill_lookahead = self.num_spec_tokens = 0
            self.max_model_len, self.max_num_scheduled_tokens = 8192, 1024
            self.max_num_running_reqs = self.max_num_active_reqs = 64
            self.vllm_config = NS(speculative_config=None)
            self.scheduler_config = NS(max_num_batched_tokens=1024, enable_chunked_prefill=True,
                                       long_prefill_token_threshold=0)
            self._pause_state = 0
            self.max_num_encoder_input_tokens = self.prefix_replay_tokens = 0
            self.local_prefill_interval = self.num_sampled_tokens_per_step = self.decode_stagger = 1
            self.prefill_capacity_bound = self.can_skip_drafts = self.cache_aware_window = False
            self.need_mamba_block_aligned_split = self.is_encoder_decoder = self.log_stats = False
            self.defer_block_free = self.model_uses_mrope = self.scheduler_reserve_full_isl = False
            self.connector = self.ec_connector = self.lora_config = self.aux_output_connector = None
            self.dynamic_sd_lookup = None
            self.async_kv_waiting, self.kv_holding_waiting = [], []
            self.deferred_waiting, self._inflight_prefills = set(), set()
            self._parked_reservations, self.reset_preempted_req_ids, self.finished_req_ids = {}, set(), set()
            self.kv_cache_manager.take_kv_cache_block_copies.return_value = ([], [])
            self.encoder_cache_manager = Mock()
            self.get_request_counts = lambda: (len(self.running), len(self.waiting))
            self._next_waiting_queue = lambda take_async_kv: self.waiting
            self._get_local_prefix_cache_hit = lambda *args: (Mock(), 0, None, False)
            self._handle_blocked_waiting_request = lambda req: True
            self._ec_transfer_pending = lambda *args: False
            self._mark_prefix_replay = lambda *args: 0
            self._set_kv_fetch_stage = self._unreserve_parked = Mock()
            self._make_cached_request_data = self._get_encoder_input_updates = Mock()
            self._get_new_block_ids_to_zero = Mock()

    def output(**kw):
        return NS(**kw, has_structured_output_requests=False, pending_structured_output_tokens=False)

    ns = dict(Fixture=Fixture, time=time, deque=deque, record_function_or_nullcontext=contextlib.nullcontext,
              PauseState=NS(UNPAUSED=0, PAUSED_ALL=1), SchedulerOutput=output, NewRequestData=Mock(),
              RequestStatus=NS(WAITING="waiting", RUNNING="running", PREEMPTED="preempted"))
    targets = [
        ("scheduler", "Scheduler", "Fixture",
         "8f5bd5d0a4ee344d23466fdb842716042673f6c9a081d5c80bae565a9d514b41"),
        ("async_scheduler", "AsyncScheduler", "Scheduler",
         "b797541a3f4eada0d3efaa5c143901f2e579c9d32a57fba22cefd6ee9a5733ee")]
    for name, cls, base, digest in targets:
        path = SOURCE / "v1/core/sched" / f"{name}.py"
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError(f"unexpected archived source {path}")
        methods = {"schedule", "_reserve_prefill_lookahead", "_update_after_schedule"}
        tree = ast.parse(source)
        target = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
        target.bases = [ast.Name(id=base, ctx=ast.Load())]
        target.body = [f for f in target.body if isinstance(f, ast.FunctionDef) and f.name in methods]
        tree.body = [target]
        exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), ns)
    return ns["AsyncScheduler"]


def synthetic(directory, rank):
    """Synthetic events exercise matching only. They are never bundled as costs."""
    header = dict(kind="config", pid=rank, rank=rank, scheduler=policy.SCHEDULER,
                  enabled=True, mode="probe", fallback=None, schema=policy.SCHEMA,
                  costs_sha256=None, visible="cpu-fake", profile={"layout": "ep6"},
                  created_s=int(time.time()))
    rows, steps = [header], []
    for i in range(60):
        cap = (None, 96, None, None, 80, None)[i % 6]
        start = (i + 1) * 300_000
        for offset in ([0, cap] if cap else [0]):
            hit = bool(cap and not offset)
            n = cap if hit else 128 - offset
            decision = "probe_chunk" if hit else "finish_or_uncovered" if offset else "probe_full"
            row = dict(kind="step", step=len(steps)+1, start_us=start+offset*1000,
                       end_us=start+(160_000 if offset else 123_000), scheduler_us=80,
                       budget=cap if hit else None, decision=decision, decode_max=8,
                       active_decoders=6, shape="short", target=str(i), offered=128-offset,
                       prompt_progress=[[str(i), offset, n, 128]], prefill_rows=n,
                       gap_us={None: 110_000, 96: 90_000, 80: 80_000}[cap],
                       decode_rows=6, timed_decoders=6, hit=hit, preemptions=0)
            rows.append(row)
            steps.append(dict(step=len(steps)+1, server_us=row["start_us"]+50,
                              replica="ep6", prefill_rows=n, decode_rows=6, preemptions=0))
    config = {"class": policy.SCHEDULER, "async_scheduling": True, "max_num_batched_tokens": 1024}
    for name, data in (("steps", steps), ("prefill", rows), ("scheduler", [config])):
        (directory / f"{name}-{rank}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in data))
