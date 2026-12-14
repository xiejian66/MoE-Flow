"""Restrict the native one-head cap to PP2 in this frozen vLLM build."""
import os
import vllm
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from moe_events import emit
from half_policy import enact

class HalfPP2Scheduler(AsyncScheduler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        cfg=self.scheduler_config
        if not (os.getenv("MOE_LAYOUT")=="pp2" and self.decode_stagger==2
                and self.parallel_config.pipeline_parallel_size==2
                and self.parallel_config.tensor_parallel_size==self.parallel_config.data_parallel_size==1
                and self.vllm_config.speculative_config is None
                and cfg.async_scheduling and cfg.enable_chunked_prefill
                and cfg.max_num_batched_tokens==self.max_num_scheduled_tokens==1024
                and cfg.max_num_seqs==64 and cfg.long_prefill_token_threshold in (0,1024)
                and self.local_prefill_interval==1 and self.connector is None
                and self.ec_connector is None and self.lora_config is None
                and not self.vllm_config.cache_config.enable_prefix_caching
                and not self.need_mamba_block_aligned_split
                and vllm.__version__.split("+")[0]=="0.34.0"):
            raise RuntimeError("unrecognized PP2 runtime for alternating prefill")
        self._half_tail=None
        self._half_block=False

    def schedule(self, throttle_prefills=False):
        return enact(self,super().schedule,throttle_prefills,emit)
