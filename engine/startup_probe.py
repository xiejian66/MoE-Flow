"""Optional startup observations for the installed vLLM worker and W4 repack path."""
import functools
import os
import time

from moe_events import emit


def observe_kv(method):
    @functools.wraps(method)
    def wrapped(worker, kv_cache_config):
        result = method(worker, kv_cache_config)
        from torch import cuda
        groups = [{"layer_names": g.layer_names, "spec": type(g.kv_cache_spec).__name__,
                   "block_tokens": g.kv_cache_spec.block_size}
                  for g in kv_cache_config.kv_cache_groups]
        if os.getenv("MOE_K1_KV_DTYPE"):
            for name,layer in worker.model_runner.model.named_modules():
                if hasattr(layer,"_k_scale") and hasattr(layer,"_v_scale"):
                    emit("kv-scales",{"module":name,"kv_cache_dtype":str(getattr(layer,"kv_cache_dtype",None)),
                                      "k_scale":layer._k_scale.detach().float().cpu().flatten().tolist(),
                                      "v_scale":layer._v_scale.detach().float().cpu().flatten().tolist(),
                                      "backend":type(getattr(layer,"impl",None)).__name__})
        emit("kv-blocks", {"server_us": time.monotonic_ns()//1000,
                           "device_uuid": str(cuda.get_device_properties(worker.device).uuid),
                           "num_blocks": kv_cache_config.num_blocks, "groups": groups,
                           "tensor_bytes": [t.size for t in kv_cache_config.kv_cache_tensors],
                           "layout": kv_cache_config.kv_cache_layout})
        return result
    return wrapped


def observe_repack(method):
    @functools.wraps(method)
    def wrapped(quantizer, layer):
        import torch
        cuda = torch.cuda
        device = layer.w13_weight_packed.device
        limit = 8192
        before = cuda.memory_allocated(device)
        start = time.monotonic_ns() // 1000
        cuda.memory._record_memory_history(enabled="all", context=None, device=device,
                                            max_entries=limit, clear_history=True)
        try:
            result = method(quantizer, layer)
            events = cuda.memory._snapshot()["device_traces"][device.index]
        finally:
            cuda.memory._record_memory_history(enabled=None, device=device)
        after = cuda.memory_allocated(device)
        # memory_allocated drops when a free is requested. A deferred free_completed
        # releases the buffer for reuse and must not subtract the same bytes again.
        current = peak = before
        counts = {"alloc": 0, "free_requested": 0}
        deltas = []
        for event in events:
            action = event["action"]
            if action not in counts:
                continue
            counts[action] += 1
            delta = event["size"] if action == "alloc" else -event["size"]
            deltas.append(delta)
            current += delta
            peak = max(peak, current)
        complete = 0 < counts["alloc"] and len(events) < limit and current == after
        emit("w4-repack", {"start_us": start, "end_us": time.monotonic_ns()//1000,
                           "layer": getattr(layer, "layer_name", None),
                           "device_uuid": str(cuda.get_device_properties(device).uuid),
                           "allocator_before_bytes": before, "allocator_after_bytes": after,
                           "reconstructed_after_bytes": current,
                           "allocator_peak_bytes": peak if complete else None,
                           "events": len(events), "actions": counts, "allocator_deltas_bytes": deltas,
                           "consistent_endpoints": complete,
                           "process_lifetime_peak_bytes": cuda.max_memory_allocated(device)})
        return result
    return wrapped
