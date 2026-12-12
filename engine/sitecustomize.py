"""Load exact, version-checked vLLM trace points without mutating site-packages."""
import importlib.abc
import importlib.machinery
import os
import sys

WORKER = "vllm.v1.worker.gpu_worker"
W4_METHOD = ("vllm.model_executor.layers.quantization.compressed_tensors."
             "compressed_tensors_moe.compressed_tensors_moe_wna16")

PATCHES = {
    "vllm.model_executor.layers.fused_moe.expert_map_manager": [
        ("        # Log EP configuration", "        from moe_events import expert_map\n        expert_map(self)\n"),
    ],
    "vllm.distributed.utils": [
        ("    return (start_layer, end_layer)",
         "    if pp_size > 1:\n        from moe_events import pp_layers\n        pp_layers(pp_rank, pp_size, start_layer, end_layer)\n"),
    ],
    "vllm.v1.engine.output_processor": [
        ("                # Produce final abort output.",
         "                from moe_events import aborted\n                aborted(req_state.request_id)\n"),

        ("            streaming_chunk_boundary = req_state.streaming_input and (",
         "            from moe_events import commit\n"
         "            commit(req_state, engine_core_output, engine_core_timestamp, finish_reason)\n"),
    ],
    "vllm.v1.core.sched.scheduler": [
        ("        # Advance the number of computed tokens for the request AFTER",
         "        from moe_events import scheduled\n"
         "        scheduled(self, scheduler_output)\n"),
    ],
}

if os.getenv("MOE_DIAG_KV") == "1":
    PATCHES[WORKER] = []
if os.getenv("MOE_DIAG_REPACK") == "1":
    PATCHES[W4_METHOD] = []


class TraceLoader(importlib.machinery.SourceFileLoader):
    def exec_module(self, module):
        super().exec_module(module)
        if module.__name__ == WORKER:
            from startup_probe import observe_kv
            worker = module.Worker
            worker.initialize_from_config = observe_kv(worker.initialize_from_config)
        elif module.__name__ == W4_METHOD:
            from startup_probe import observe_repack
            quant = module.CompressedTensorsWNA16MoEMethod
            quant.process_weights_after_loading = observe_repack(quant.process_weights_after_loading)

    def get_code(self, fullname):
        source = self.get_data(self.path).decode("utf-8")
        for marker, addition in PATCHES[fullname]:
            if source.count(marker) != 1:
                raise ImportError(f"Unsupported trace point in {self.path}")
            source = source.replace(marker, addition + marker)
        return self.source_to_code(source, self.path)


class TraceFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname in PATCHES:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            spec.loader = TraceLoader(fullname, spec.origin)
            return spec
        return None


if os.getenv("MOE_EVENT_DIR"):
    sys.meta_path.insert(0, TraceFinder())
