"""PP2 two-stage prefill: keep native queue order, tokens, KV and sampling."""
from __future__ import annotations
import copy
from collections import Counter
import json
import time
from pp_policy import split_load

WIDTH=64

def pick(s, throttle):
    """A single untouched 127/128-token head and two occupied decode turns."""
    if throttle or len(s.waiting)!=1 or s.get_request_counts()[1]!=1:
        return None
    if (s.deferred_waiting or s.num_waiting_for_streaming_input
            or len(s.running) >= s.max_num_active_reqs or s.prefill_capacity_bound
            or s._pause_state.name!="UNPAUSED" or s.get_kv_cache_usage()>=.85):
        return None
    head=s.waiting.peek_request()
    if (head.status.name!="WAITING" or head.resumable or head.use_structured_output
            or head.num_preemptions or head.num_computed_tokens or head.num_in_flight_tokens
            or head.num_output_placeholders or head.num_output_tokens
            or head.num_prompt_tokens not in (127,128) or head.max_tokens!=256
            or not getattr(head.sampling_params,"ignore_eos",False)):
        return None
    load=split_load(s.running,s.current_step+1)
    # Both decode turns must be resident. Cover observed batches using the
    # original graph grid; decline small starts, drains, and outliers.
    if not load or min(load)<12 or max(load)>32:
        return None
    return dict(head=head.request_id,total=head.num_prompt_tokens,
                due=load[0],other=load[1],cap=WIDTH)

def capped_call(s, orig, throttle):
    cfg=s.scheduler_config
    tmp=copy.copy(cfg)
    if tmp is cfg:
        raise RuntimeError("could not isolate scheduler configuration")
    tmp.long_prefill_token_threshold=WIDTH
    s.scheduler_config=tmp
    try:
        return orig(throttle)
    finally:
        s.scheduler_config=cfg

def enact(s,orig,throttle,log):
    pending=s._half_tail
    plan=None if pending or s._half_block else pick(s,throttle)
    out=capped_call(s,orig,throttle) if plan else orig(throttle)
    preempted=bool(out.preempted_req_ids)
    if pending or plan:
        ticket=plan or pending
        want=WIDTH if plan else ticket["total"]-WIDTH
        got=out.num_scheduled_tokens.get(ticket["head"],0)
        exact=got==want and not preempted
        if pending:
            exact=exact and pending["at"]+1==s.current_step
        log("pphalf",dict(event="head" if plan else "tail",us=time.monotonic_ns()//1000,
            step=s.current_step,got=got,want=want,ok=exact,preempted=preempted,
            scheduled=sum(out.num_scheduled_tokens.values()),**ticket))
        s._half_tail=dict(plan,at=s.current_step) if plan and exact else None
        if not exact:
            s._half_block=True
    if preempted:
        if not s._half_block:
            log("pphalf",dict(event="disable",us=time.monotonic_ns()//1000,
                              step=s.current_step,reason="preempted"))
        s._half_block=True
    return out

def audit(root,start,stop):
    paths=list(root.glob("pphalf-*.jsonl"))
    if not paths:
        return dict(matched=0,recorded=0,complete=False,reason="no alternating decode turns eligible")
    if len(paths)!=1:raise ValueError("multiple PP2 schedulers")
    records=[json.loads(l) for l in paths[0].read_bytes().splitlines()]
    issues=[]; waiting=None; pairs=[]; prev=0
    for r in records:
        if r["us"]<prev:raise ValueError("nonmonotone PP2 sequence")
        prev=r["us"]
        if r["event"]=="disable" or not r["ok"]:
            issues.append(r);waiting=None;continue
        if r["event"]=="head":
            if waiting is not None or r["got"]!=64 or r["total"] not in (127,128):
                raise ValueError("ambiguous head")
            waiting=r
        elif r["event"]=="tail":
            if (not waiting or waiting["step"]+1!=r["step"] or r["head"]!=waiting["head"]
                    or waiting["got"]+r["got"]!=waiting["total"] or r["at"]!=waiting["step"]):
                raise ValueError("tail contract")
            pairs.append((waiting,r));waiting=None
        else:
            raise ValueError("unknown schedule operation")
    if waiting:issues.append(waiting)
    active=[(a,b) for a,b in pairs if start<=a["us"]<stop]
    return dict(matched=len(active),recorded=len(pairs),complete=not issues,errors=issues,
                tails_within=sum(b["us"]<stop for a,b in active),
                budgets=dict(Counter(str(a["got"])+"+"+str(b["got"]) for a,b in active)),
                first=active[0] if active else None,last=active[-1] if active else None)
