"""Optional PP2 decode-shape balance. Never write a request's step or token state."""
import os
import time

import vllm
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from moe_events import emit
from pp_policy import defer_one


class BalancedPP2Scheduler(AsyncScheduler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if not (os.getenv("MOE_LAYOUT") == "pp2" and self.decode_stagger == 2
                and self.parallel_config.pipeline_parallel_size == 2
                and self.parallel_config.data_parallel_size == 1
                and self.vllm_config.speculative_config is None
                and self.vllm_config.scheduler_config.async_scheduling
                and self.local_prefill_interval == 1
                and vllm.__version__.split("+")[0] == "0.34.0"):
            raise RuntimeError("PP2 scheduler contract mismatch")
        self._owed = None
        self._stop_balance = False

    def schedule(self,throttle_prefills=False):
        owed = self._owed
        plan = None if self._stop_balance else defer_one(self,throttle_prefills,owed)
        out = super().schedule(bool(plan) or throttle_prefills)
        if owed is not None:
            paid = owed in out.num_scheduled_tokens
            emit("balance",dict(us=time.monotonic_ns()//1000, step=self.current_step,
                 event="next", admitted=paid, head=owed))
            self._owed = None
            if not paid:
                # Already released the throttle. Do not compound native delay.
                self._stop_balance = True
        if plan is not None:
            head, due, other = plan
            hit = bool(out.num_scheduled_tokens) and head not in out.num_scheduled_tokens
            emit("balance",dict(us=time.monotonic_ns()//1000, step=self.current_step,
                 event="defer",head=head,due=due,other=other,hit=hit,
                 actual=sum(out.num_scheduled_tokens.values())))
            if hit:
                self._owed = head
            else:
                self._stop_balance = True
        if out.preempted_req_ids:
            self._stop_balance = True
        return out
