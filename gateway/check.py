"""Offline checks for fixed assignments, causal routing, and fragmented SSE fields."""
import json
from collections import Counter
from serve import Replica, choose, chunk_stage_cost, clock_us, has_generation, parse_metrics, static_replica


def main():
    main = Replica("main", 18101, 3)
    aux = Replica("aux", 18102, 1)
    groups = [main, aux]
    counts = Counter(static_replica(groups, str(i)).name for i in range(1000))
    assert all(static_replica(groups, str(i)) is static_replica(groups, str(i)) for i in range(1000))
    assert all(counts.values()) and len(counts) == 2
    main.pending["ticket"] = (4096,clock_us())
    assert choose(groups, "backlog", "r1", 128, {})[0] is aux
    cfg = {r.name: dict(kv_capacity_tokens=65536, decode_base_ms=5, decode_ms_per_seq=1,
                        chunk_tokens=64, kv_reserve_tokens=32, itl_slo_ms=100,
                        prefill_stage_tok_s=[1000]) for r in groups}
    now = clock_us()
    for r in groups:
        r.sample_us = now
        r.metrics["kv_cache_usage_perc"] = 0.01
    assert choose(groups, "deadline", "r1", 128, cfg)[0] is aux
    aux.metrics["kv_cache_usage_perc"] = 1
    assert choose(groups, "deadline", "r1", 128, cfg)[0] is main
    aux.sample_us = 0
    r, reason = choose(groups, "deadline", "r1", 128, cfg)
    assert r is aux and "fallback" in reason
    stage_cfg = dict(prefill_stage_tok_s=[10_000,12_000],
                     stage_cost_table=[dict(rows=64,stage_ms=[22,20]),dict(rows=128,stage_ms=[25,23])])
    assert chunk_stage_cost(stage_cfg,0)==[0,0] and chunk_stage_cost(stage_cfg,91)==[25,23]
    aux.sample_us=clock_us()
    main.pending.clear()
    r, reason=choose(groups,"guarded-backlog","r2",128,cfg)
    assert r is main and reason["eligible_replicas"]==["main"]
    aux.metrics["kv_cache_usage_perc"]=0
    cfg["main"]["ttft_intercept_ms"]=100
    assert choose(groups,"deadline","r2",128,cfg)[0] is aux
    r,reason=choose(groups,"guarded-backlog","r2",128,cfg)
    assert r is main and len(reason["eligible_replicas"])==2
    prefix = bytearray()
    pieces = [b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
              b': heartbeat\n', b'data: {"choices":[{"delta":{"cont', b'ent":"h"}}]}\n\n']
    assert [has_generation(prefix, c) for c in pieces] == [False, False, False, True]
    metrics = parse_metrics('vllm:num_requests_waiting{engine="0"} 1\nvllm:num_requests_waiting{engine="1"} 2\n'
                            'vllm:kv_cache_usage_perc{engine="0"} 0.3\nvllm:kv_cache_usage_perc{engine="1"} 0.7')
    assert metrics == {"num_requests_waiting": 3, "kv_cache_usage_perc": 0.7}
    print(json.dumps(dict(static_assignment=counts, fragmented_sse="pass",
                     backlog="pass", deadline="pass", missing_telemetry="fallback", metrics=metrics)))


if __name__ == "__main__":
    main()
