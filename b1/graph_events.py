"""Called after submission of a FULL replay. No device read or synchronize."""
import os
import time

_sink = None


def record(desc, batch):
    global _sink
    if _sink is None:
        import pathlib
        path = pathlib.Path(os.environ["MOE_EVENT_DIR"])/f"graphs-{os.getpid()}.csv"
        _sink = path.open("x", buffering=1)
        _sink.write("us,requests,logical,physical,uniform\n")
    _sink.write(f"{time.monotonic_ns()//1000},{batch.num_reqs},{batch.num_tokens},"
                f"{desc.num_tokens},{desc.uniform_token_count or 0}\n")


_mixed_sink = None


def mixed(desc, batch):
    """Host submission only. No CUDA operation, event or device read."""
    global _mixed_sink
    if _mixed_sink is None:
        from pathlib import Path
        path = Path(os.environ["MOE_EVENT_DIR"])/f"mixed-{os.getpid()}.csv"
        _mixed_sink = path.open("x",buffering=1)
        _mixed_sink.write("us,requests,logical,physical,mode\n")
    _mixed_sink.write(f"{time.monotonic_ns()//1000},{batch.num_reqs},{batch.num_tokens},"
                      f"{batch.num_tokens_after_padding},{desc.cg_mode.name}\n")
