"""Optional vLLM 0.34 scheduler for development S2, enabled with --scheduler-cls."""
import json
import os
import time
from pathlib import Path

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.sched.async_scheduler import AsyncScheduler


def us():
    return time.monotonic_ns() // 1000


class BudgetMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.vllm_config.speculative_config is not None:
            raise ValueError("S2 is calibrated for standard autoregressive decoding")
        path = os.environ.get("MOE_S2_COSTS")
        fixed = os.environ.get("MOE_S2_FIXED_PREFILL")
        self.fixed_prefill = int(fixed) if fixed else None
        if fixed and (path or self.fixed_prefill <= 0):
            raise ValueError("set one positive fixed prefill allowance or an adaptive cost table")
        self.costs = json.loads(Path(path).read_text()) if path else []
        self.last_token = {}
        self.inflight_steps = {}
        self.step_rows = {}
        self.prefill_budget = None
        self.last_prefill = us()
        self.prompt_progress_at = {}
        logdir = Path(os.environ["MOE_EVENT_DIR"])
        self.budget_log = (logdir / f"budgets-{os.getpid()}.jsonl").open("x", buffering=1)

    def schedule(self, *args, **kwargs):
        now = us()
        decoders = [r for r in self.running if r.num_computed_tokens >= r.num_prompt_tokens]
        # Observe admitted long prompts and the native waiting head. The
        # fairness clock for a long prompt is independent of other advances.
        prompts = [r for r in self.running if r.num_computed_tokens < r.num_prompt_tokens]
        if self.waiting:
            prompts.append(self.waiting.peek_request())
        long_stalls = [(now - self.prompt_progress_at.setdefault(r.request_id, now), r.request_id)
                       for r in prompts if r.num_prompt_tokens > 2048 and r.num_computed_tokens < r.num_prompt_tokens]
        oldest_long_us, oldest_long_id = max(long_stalls, default=(0, None))
        times = [self.last_token[r.request_id] for r in decoders if r.request_id in self.last_token]
        slack = max(0, 100_000 - (now - min(times))) if times else 100_000
        dec = len(decoders)
        self.prefill_budget = None
        reason = "native"
        if dec and self.fixed_prefill is not None:
            self.prefill_budget = self.fixed_prefill
            reason = "fixed"
        elif dec and self.costs:
            bins = sorted({r["decode_max"] for r in self.costs if r["decode_max"] >= dec})
            if bins:
                candidates = [r for r in self.costs if r["decode_max"] == bins[0]
                              and r["samples"] >= 8]
                limits = [r["prefill_max"] for r in candidates if r["prefill_max"] > 0]
                if limits:
                    allowed = [r["prefill_max"] for r in candidates if r["p95_us"] <= slack]
                    self.prefill_budget = max(allowed, default=0)
                    reason = "deadline"
                    if max(now - self.last_prefill, oldest_long_us) > 100_000:
                        # Give queued long requests bounded opportunities to advance.
                        if self.prefill_budget < min(limits):
                            self.prefill_budget = min(limits)
                            reason = "prefill_progress"
        chosen = self.prefill_budget
        try:
            out = super().schedule(*args, **kwargs)
        finally:
            self.prefill_budget = None
        if out.num_scheduled_tokens:
            self.inflight_steps[id(out)] = (now, us()-now, dec, chosen, slack, reason, oldest_long_us, oldest_long_id)
        return out

    def _reserve_prefill_lookahead(self, request, num_computed_tokens, num_new_tokens):
        # Cap only actual prompt rows. Leave decode and all native block limits intact.
        left = max(0, request.num_prompt_tokens - num_computed_tokens)
        if self.prefill_budget is not None and left > 0:
            num_new_tokens = min(num_new_tokens, self.prefill_budget)
        allocated = super()._reserve_prefill_lookahead(request, num_computed_tokens, num_new_tokens)
        if self.prefill_budget is not None:
            self.prefill_budget -= min(left, allocated)
        return allocated

    def _update_after_schedule(self, out):
        for rid in out.finished_req_ids:
            self.last_token.pop(rid, None)
            self.prompt_progress_at.pop(rid, None)
        if out.num_scheduled_tokens:
            prompt_progress = []
            for rid, rows in out.num_scheduled_tokens.items():
                req = self.requests[rid]
                n = min(rows, max(0, req.num_prompt_tokens - req.num_computed_tokens))
                if n:
                    prompt_progress.append((rid, req.num_computed_tokens, n, req.num_prompt_tokens))
                    if req.num_prompt_tokens > 2048:
                        if req.num_computed_tokens + n >= req.num_prompt_tokens:
                            self.prompt_progress_at.pop(rid, None)
                        else:
                            self.prompt_progress_at[rid] = us()
            prefill = sum(r[2] for r in prompt_progress)
            # _update_after_schedule runs before schedule returns; retain actual rows
            # alongside the original scheduler output through asynchronous execution.
            self.step_rows[id(out)] = (prefill, sum(out.num_scheduled_tokens.values()) - prefill, prompt_progress)
            if prefill:
                self.last_prefill = us()
        return super()._update_after_schedule(out)

    def update_from_output(self, scheduler_output, model_runner_output):
        groups = super().update_from_output(scheduler_output, model_runner_output)
        end = us()
        for batch in groups.values():
            for output in batch.outputs:
                if output.finish_reason is not None:
                    self.last_token.pop(output.request_id, None)
                elif output.new_token_ids:
                    self.last_token[output.request_id] = end
        ticket = self.inflight_steps.pop(id(scheduler_output), None)
        if ticket is not None:
            pre, dec, prompt_progress = self.step_rows.pop(id(scheduler_output))
            start, scheduler_us, active, cap, slack, reason, oldest_us, oldest_id = ticket
            print(json.dumps(dict(start_us=start, end_us=end, active_decoders=active,
                  prefill_rows=pre, decode_rows=dec, budget=cap, available_us=slack,
                  decision=reason, scheduler_us=scheduler_us, prompt_progress=prompt_progress,
                  oldest_observed_long_us=oldest_us, oldest_observed_long_id=oldest_id)), file=self.budget_log)
        return groups


class BudgetScheduler(BudgetMixin, Scheduler):
    pass


class AsyncBudgetScheduler(BudgetMixin, AsyncScheduler):
    pass
