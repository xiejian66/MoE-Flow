"""Measure a fixed burst's effect on streams already decoding when the first long prompt arrives."""
import argparse
import json
from pathlib import Path
import sys

from score import index, load, percentile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"analysis"))
from burst_recovery import measure


def replay(plan, client, engine, gateway_log=None):
    inputs=load(plan)
    early=[r["request_id"] for r in inputs if r["input_tokens"]<=2048]
    long=[r["request_id"] for r in inputs if r["input_tokens"]>2048]
    if not long or not early:
        raise ValueError("both long arrivals and earlier short streams are required")
    observations=index(load(client/"client.jsonl"))
    routes=index(load(engine/"routes.jsonl"))
    commits=index(load(engine/"tokens.jsonl"))
    if not set(long)<=routes.keys():
        raise ValueError("some long arrivals were missing at the gateway")
    injection=min(routes[rid]["server_us"] for rid in long)
    last_admission=max(routes[rid]["server_us"] for rid in long)
    final=max(r["server_end_us"] for r in commits.values())
    unaffected=[]
    active=[]
    for rid in early:
        if rid not in commits:
            continue
        r=commits[rid]
        times=r["token_times_us"]
        if len(times)<2 or not times[1]<=injection<r["server_end_us"]:
            continue
        gaps=[(b-a,a,b) for a,b in zip(times,times[1:]) if a<last_admission+100_000 and b>=injection]
        next_commit=next((t for t in times if t>injection),None)
        maximum=max((g[0] for g in gaps),default=None)
        active.append(dict(request_id=rid,replica=routes[rid]["replica"],next_token_after_injection_us=(
            next_commit-injection if next_commit is not None else None),max_overlapping_itl_us=maximum))
        if maximum is not None and maximum<=100_000:
            unaffected.append(rid)
    observed_sends=[observations[rid]["send_us"] for rid in long if observations.get(rid,{}).get("send_us") is not None]
    queue=load(engine/"queue.jsonl")
    idle=next((r["at_us"] for r in queue if r["at_us"]>=last_admission and r["outstanding"]==0),None)
    first_route=min(rec["server_us"] for rec in routes.values())
    obs_window=[r for r in queue if first_route<=r["at_us"]<=final]
    evidence=measure(engine,gateway_log,client/"client.jsonl") if gateway_log else {}
    onset=evidence.get("quiet_onset_after_last_route_s")
    last_route=max(rec["server_us"] for rec in routes.values())
    score=json.loads((engine/"score.json").read_text())
    return dict(measurement=client.name,send_valid=score["send_valid"],early_requests=len(early),long_requests=len(long),
        active_at_first_long=len(active),active_with_all_overlapping_itl_le_100ms=len(unaffected),
        first_long_admitted_us=injection,last_long_admitted_us=last_admission,
        last_long_to_last_engine_completion_s=(final-last_admission)/1e6,
        last_long_to_first_observed_gateway_idle_s=(idle-last_admission)/1e6 if idle else None,
        queue_recovery_rule=dict(max_waiting=1,max_outstanding=1,sustain_s=3,max_sample_gap_s=2),
        gateway_peak_waiting=max((r["waiting"] for r in obs_window),default=None),
        last_long_to_sustained_recovery_s=onset+(last_route-last_admission)/1e6 if onset is not None else None,
        gateway=evidence,
        last_long_send_to_all_client_ends_s=(max(r["end_us"] for r in observations.values())-max(observed_sends))/1e6
                if len(observed_sends)==len(long) else None,
        p95_time_to_next_engine_token_us=percentile([r["next_token_after_injection_us"] for r in active
                                                   if r["next_token_after_injection_us"] is not None]),
        stalled_more_than_100ms=sum((r["max_overlapping_itl_us"] or 0)>100_000 for r in active),
        planned=len(inputs),routed=len(routes),token_records=len(commits),active_streams=active)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("client",type=Path)
    p.add_argument("engine",type=Path)
    p.add_argument("--gateway","--gateway-log",dest="gateway_log",type=Path,help="complete gateway route, end and queue archive")
    a=p.parse_args()
    print(json.dumps(replay(a.manifest,a.client,a.engine,a.gateway_log),indent=2))
