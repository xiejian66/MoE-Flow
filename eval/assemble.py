"""Isolate one WSL replay from recovered gateway/engine files and recompute metrics."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from score import coverage, index, load, queue_stats, rows_from, score
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"analysis"))
from queue_samples import samples
from window_bounds import bounds, queue_bounds


def write_rows(path, rows):
    with path.open("x") as f:
        for row in rows:
            f.write(json.dumps(row,separators=(",",":"))+"\n")


def edge(probes,target):
    # If the response arrived before T, the server sampled before T. If the
    # probe was sent after T, its server sample must also lie after T.
    before=max((r for r in probes if r["end_us"]<=target),key=lambda r:r["server_us"])
    after=min((r for r in probes if r["start_us"]>=target),key=lambda r:r["server_us"])
    left=before["server_us"]
    right=after["server_us"]
    t0=(before["start_us"]+before["end_us"])/2
    t1=(after["start_us"]+after["end_us"])/2
    if left>right or t0>=t1:
        raise ValueError("nonmonotonic boundary observations")
    return dict(lower_us=left,upper_us=right,estimate_us=round(left+(target-t0)/(t1-t0)*(right-left)))


def main(a):
    meta = json.loads((a.run/"client-meta.json").read_text())
    if meta["workload"] == "formal" and not a.clock_after:
        raise ValueError("formal run requires clock bounds before and after replay")
    clock = json.loads(a.clock.read_text())
    post = json.loads(a.clock_after.read_text()) if a.clock_after else clock
    epochs={obj["client_boot_id"] for obj in (meta,clock,post) if obj.get("client_boot_id")}
    if len(epochs)>1:
        raise ValueError("replay and clock probes span different client boot IDs")
    replay_clock = meta.get("clock","mono")
    if replay_clock=="time.monotonic_ns//1000":
        replay_clock="mono"
    if {clock.get("clock","mono"), post.get("clock","mono")}!={replay_clock}:
        raise ValueError("clock mapping and replay use different WSL timebases")
    if meta["workload"]=="formal" and replay_clock!="raw":
        raise ValueError("formal WSL scoring requires CLOCK_MONOTONIC_RAW")
    lower = max(post["lower_us"], clock["lower_us"])
    upper = min(post["upper_us"], clock["upper_us"])
    windowfile=a.run/"window-probes.jsonl"
    use_probes=windowfile.exists()
    if not use_probes and lower>upper:
        raise ValueError("incompatible clock intervals")
    if meta["workload"]=="formal" and not use_probes:
        raise ValueError("formal acceptance requires boundary probes")
    offset = (lower+upper)//2
    ids = index(load(a.manifest))
    ws0=meta["origin_us"]+round(a.start_s*1e6)
    ws1=ws0+round(a.duration_s*1e6)
    if use_probes:
        if not a.clock_after:
            raise ValueError("need post-drain probes")
        probes=clock["probes"]+post["probes"]+[r for r in load(windowfile) if "server_us" in r]
        start_edge=edge(probes,ws0)
        stop_edge=edge(probes,ws1)
        first=clock["probes"][-1]["server_us"]
        last=post["probes"][-1]["server_us"]
    else:
        first=meta["origin_us"]+lower
        last=max(r["end_us"] for r in rows_from(a.run/"client.jsonl"))+upper
        start_edge=dict(estimate_us=ws0+offset,lower_us=ws0+lower,upper_us=ws0+upper)
        stop_edge=dict(estimate_us=ws1+offset,lower_us=ws1+lower,upper_us=ws1+upper)
    out = a.out
    out.mkdir(parents=True,exist_ok=False)
    (out/"assemble-command.json").write_text(json.dumps(sys.argv,ensure_ascii=False)+"\n")
    with a.gateway_log.open() as log:
        queue = [r for r in samples(log) if first-2_000_000<=r["at_us"]<=last+2_000_000]
    routes = [ev for ev in rows_from(a.gateway_log) if ev["event"]=="route" and first<=ev["server_us"]<=last]
    for event in routes:
        if event["request_id"] not in ids:
            raise ValueError(f"unexpected overlapping traffic: {event['request_id']}")
    index(routes)
    tokens = [r for path in a.tokens for r in rows_from(path) if r["request_id"] in ids and
              first <= r["server_end_us"] <= last]
    index(tokens)
    steps = [r for path in a.steps for r in rows_from(path) if first<=r["server_us"]<=last]
    write_rows(out/"tokens.jsonl",tokens)
    write_rows(out/"queue.jsonl",queue)
    write_rows(out/"routes.jsonl",routes)
    write_rows(out/"steps.jsonl",steps)
    s0=start_edge["estimate_us"]
    options = SimpleNamespace(run=a.run,manifest=a.manifest,start_s=a.start_s,duration_s=a.duration_s,
               server_start_us=s0,server_stop_us=stop_edge["estimate_us"],tokens=out/"tokens.jsonl",queue=out/"queue.jsonl",
               lag_limit_ms=a.lag_limit_ms,details=out/"per-request.jsonl")
    result = score(options)
    gateway_ids={r["request_id"] for r in routes}
    tokens_by_id=index(tokens)
    missing=sorted(gateway_ids - tokens_by_id.keys())
    untracked=sorted(tokens_by_id.keys() - gateway_ids)
    aborted=[r for r in tokens if r["finish_reason"]=="abort"]
    archive=Path(__file__).resolve().parents[1]/"runs"
    replay_path=a.run.resolve()
    if replay_path.is_relative_to(archive):
        run_id=replay_path.relative_to(archive).parts[0]
    else:
        run_id=a.run.parent.name if a.run.name=="replay" else a.run.name
    result.update(client_run_id=run_id,server_start_us=s0,server_stop_us=stop_edge["estimate_us"],
                  route_count=len(routes),mapping="monotonic_boundary_probes" if use_probes else "constant_offset",
                  start_edge=start_edge,stop_edge=stop_edge,
                  tokens_matched=len(tokens),queue_samples=len(queue),step_records=len(steps))
    result.update(routed_without_token_record=missing,token_record_without_route=untracked,
                  aborts_recorded=len(aborted),aborted_output_tokens=sum(len(r["token_ids"]) for r in aborted))
    drain_path=a.run.parent/"drain.jsonl"
    if drain_path.exists():
        observations=load(drain_path)
        result["drain_confirmed"]=bool(observations and observations[-1].get("drained"))
    result["matched_engine"] = result["matched_engine"] and not missing and not untracked
    if not result["matched_engine"] or (meta["workload"]=="formal" and not result.get("drain_confirmed")):
        result["accepted_levels"]=[]
    if not use_probes:
        result.update(offset_lower_us=lower,offset_upper_us=upper)
    if use_probes:
        outer_us=stop_edge["upper_us"]-start_edge["lower_us"]
        inner_us=stop_edge["lower_us"]-start_edge["upper_us"]
        result.update(bounds(start_edge,stop_edge,tokens))
        result["queue_edge_bounds"]=queue_bounds(start_edge,stop_edge,queue,result["planned"]/a.duration_s)
        levels=[8,16,32,64,128,256]
        guaranteed={str(k):0.0 for k in levels}
        if inner_us>0:
            inner=coverage(tokens,start_edge["upper_us"],stop_edge["lower_us"],100_000,levels)
            guaranteed={k:v*inner["window_us"]/outer_us for k,v in inner["fraction_at_or_above"].items()}
        result["guaranteed_coverage_lower_bound"]=guaranteed
        if meta["workload"]=="formal" and (inner_us<600_000_000 or not result["queue_edge_bounds"]["certified_stable"]):
            result["accepted_levels"]=[]
    if meta["workload"]=="formal" and result["accepted_levels"]:
        levels={k for k in result["accepted_levels"] if result["guaranteed_coverage_lower_bound"][str(k)]>=.90}
        corners=[]
        for left in (start_edge["lower_us"],start_edge["upper_us"]):
            for right in (stop_edge["lower_us"],stop_edge["upper_us"]):
                state=queue_stats(queue,left,right,result["planned"]/a.duration_s)
                corners.append(dict(start_us=left,stop_us=right,queue=state))
                if not state["stable"]:
                    levels.clear()
        result["queue_clock_corners"]=corners
        result["accepted_levels"]=sorted(levels)
    (out/"score.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("--clock",type=Path,required=True)
    p.add_argument("--clock-after",type=Path)
    p.add_argument("--gateway-log",type=Path,required=True)
    p.add_argument("--tokens",type=Path,nargs="+",required=True)
    p.add_argument("--steps",type=Path,nargs="*",default=[])
    p.add_argument("--start-s",type=float,default=0)
    p.add_argument("--duration-s",type=float,required=True)
    p.add_argument("--lag-limit-ms",type=float,required=True)
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())
