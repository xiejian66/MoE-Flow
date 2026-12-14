"""Diagnostic-only EP6 host observations. Copy into prefill/ only in a new build."""
import json
import os
from pathlib import Path
import time


def install(patches):
    if os.environ["MOE_LAYOUT"] != "ep6" or os.environ["B1_PREFILL_MODE"] != "probe":
        raise ValueError("DP padding observations require an isolated EP6 Pprobe")
    patches.setdefault("vllm.v1.worker.gpu.dp_utils", []).append((
        "    # Full width, dead slots included: returned in DPSyncState, whose",
        "        from prefill.dp_padding import before\n"
        "        before(dp_rank, tensor)\n\n"))
    patches.setdefault("vllm.v1.worker.gpu.model_runner", []).append((
        "        self.kv_connector.finish_forward()",
        "        from prefill.dp_padding import after\n"
        "        after(self.dp_rank, dp_sync_state, batch_desc, input_batch,\n"
        "              num_toks, scheduler_output, dummy_run)\n"))


class Journal:
    def __init__(self):
        self.origin = None
        self.pending = None
        self.stream = None
        self.seq = 0

    def before(self, rank, tensor):
        # Existing CPU all_reduce has completed. tensor[0] gets overwritten later.
        if tensor.device.type != "cpu" or tuple(tensor.shape) != (7,6):
            raise ValueError("requires the v0.34.0 six-rank CPU coordination tensor")
        self.seq += 1
        self.pending = None
        queries = tensor[3].tolist()
        # Non-uniform prefills set max_query_len=None (-1). Keep sparse decode controls.
        if -1 not in queries and self.seq % 128:
            return
        widths = tensor[0].tolist()
        if any(widths):
            self.pending = (rank, widths, tensor[1].tolist(), queries)

    def after(self, rank, state, desc, batch, local, output, dummy):
        if self.pending is None:
            return
        owner, widths, modes, queries = self.pending
        self.pending = None
        if (rank != owner or state is None or state.num_tokens_across_dp.device.type != "cpu"
                or desc.num_ubatches != 1 or local != widths[rank]):
            raise ValueError("unsupported DP path or missing CPU agreement")
        # This is a host submission, never a GPU timer. Keep only multi-token prompt IDs.
        prompts = [] if dummy else [[k, int(n)] for k,n in output.num_scheduled_tokens.items() if n > 1]
        event = dict(seq=self.seq, rank=rank, pid=os.getpid(), us=time.monotonic_ns()//1000,
            requested=widths, local_modes=modes, max_query=queries, logical=int(local),
            agreed=state.num_tokens_across_dp.tolist(), physical=int(batch.num_tokens_after_padding),
            descriptor=int(desc.num_tokens), mode=desc.cg_mode.name,
            eager=bool(state.eager), dummy=bool(dummy), prompts=prompts)
        if self.stream is None:
            dest = Path(os.environ["MOE_EVENT_DIR"])/f"dp-padding-{rank}.jsonl"
            self.stream = dest.open("x",encoding="utf8",buffering=1)
        self.stream.write(json.dumps(event,separators=(",",":"))+"\n")


_journal = Journal()
before = _journal.before
after = _journal.after
