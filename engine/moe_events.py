import json
import os
import time
from pathlib import Path

files = {}
inflight = {}
step = 0
capture_routes = os.getenv("MOE_CAPTURE_ROUTES") == "1"


def emit(name, data):
    key = os.getpid(), name
    if key not in files:
        files[key] = (Path(os.environ["MOE_EVENT_DIR"]) / f"{name}-{key[0]}.jsonl").open("a", buffering=1)
    files[key].write(json.dumps(data, separators=(",", ":")) + "\n")


def commit(state, output, core_time, reason):
    if core_time is None:
        raise RuntimeError("Expected EngineCoreOutputs.timestamp")
    timestamp = int(core_time * 1000000)
    ident = state.external_req_id
    # vLLM prepends the endpoint type; keep original ID too.
    normalized = ident.removeprefix("chatcmpl-")
    if ident.startswith("cmpl-"):
        normalized = ident.removeprefix("cmpl-").removesuffix("-0")
    row = inflight.setdefault(state.request_id, {"request_id":normalized, "external_request_id":ident,
        "token_times_us":[], "token_ids":[], "prompt_tokens":len(state.prompt_token_ids or [])})
    ids = output.new_token_ids
    row["token_times_us"].extend([timestamp] * len(ids))
    row["token_ids"].extend(ids)
    if reason is not None:
        row["server_end_us"] = timestamp
        row["finish_reason"] = str(reason)
        emit("tokens", row)
        del inflight[state.request_id]


def scheduled(sched, out):
    global step
    if not out.num_scheduled_tokens:
        return
    step += 1
    if step == 1:
        cfg = sched.vllm_config.scheduler_config
        emit("scheduler", {"class": type(sched).__module__ + "." + type(sched).__qualname__,
                           "async_scheduling": cfg.async_scheduling,
                           "max_num_batched_tokens": cfg.max_num_batched_tokens})
    prefill = decode = decode_reqs = 0
    route_rows = [] if capture_routes else None
    for rid, n in out.num_scheduled_tokens.items():
        req = sched.requests[rid]
        p = min(n, max(0, req.num_prompt_tokens - req.num_computed_tokens))
        prefill += p
        decode += n - p
        decode_reqs += int(n > p)
        if route_rows is not None:
            route_rows.append({"request_id":rid,"external_request_id":getattr(req,"external_req_id",None),
                               "start":req.num_computed_tokens,"rows":n,"prompt_tokens":req.num_prompt_tokens})
    if route_rows is not None:
        emit("route-steps", {"server_us":time.monotonic_ns()//1000,"pid":os.getpid(),"step":step,
                             "requests":route_rows})
    emit("steps", {"server_us":time.monotonic_ns()//1000,"pid":os.getpid(),"step":step,
        "replica":os.environ["MOE_LAYOUT"], "prefill_rows":prefill, "decode_rows":decode,
        "decode_requests":decode_reqs,"scheduled_requests":len(out.num_scheduled_tokens),
        "waiting":len(sched.waiting),"running":len(sched.running),
        "preemptions":len(out.preempted_req_ids or ()), "kv_usage":sched.kv_cache_manager.usage})

owners_seen = set()


def expert_map(manager):
    if not manager.use_ep or manager.ep_rank in owners_seen:
        return
    emit("expert-map", {"ep_rank":manager.ep_rank, "ep_size":manager.ep_size,
        "strategy":manager.placement_strategy, "local":manager.local_num_experts,
        "global":manager.global_num_experts, "local_to_global":manager.get_compressed_map_string()})
    owners_seen.add(manager.ep_rank)


def aborted(request_id):
    row = inflight.pop(request_id, None)
    if row is not None:
        row["server_end_us"] = time.monotonic_ns() // 1000
        row["finish_reason"] = "abort"
        emit("tokens", row)


stage_splits = set()


def pp_layers(rank, size, start, end):
    key = rank, size, start, end
    if key not in stage_splits:
        emit("pp-layers", dict(rank=rank, pp_size=size, start_inclusive=start, end_exclusive=end))
        stage_splits.add(key)
