"""Log worker-side profiler control and trace export only in a dedicated diagnostic."""
import functools
import json
import os
from pathlib import Path
import time


def install(folder, rank):
    import torch
    from vllm.profiler.wrapper import TorchProfilerWrapper

    path = Path(folder)/f"profile-control-{rank}-{os.getpid()}.jsonl"
    stream = path.open("x", buffering=1)

    def instrument(cls, method, label):
        implementation = getattr(cls, method)
        @functools.wraps(implementation)
        def measured(self, *args, **kwargs):
            before = time.monotonic_ns()
            try:
                return implementation(self, *args, **kwargs)
            finally:
                after = time.monotonic_ns()
                stream.write(json.dumps(dict(rank=rank, event=label, start_ns=before, end_ns=after,
                                             elapsed_ms=(after-before)/1e6))+"\n")
        setattr(cls, method, measured)

    instrument(TorchProfilerWrapper, "_start", "worker_start")
    instrument(TorchProfilerWrapper, "_stop", "worker_stop_including_export_and_table")
    instrument(torch.profiler.profile, "export_chrome_trace", "chrome_trace_export")
