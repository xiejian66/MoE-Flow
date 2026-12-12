"""Attribute a visible TTFT using same-host intervals and bounded cross-host intervals."""
import argparse
from bisect import bisect_left, bisect_right
import json
from pathlib import Path

from score import index, load, rows_from
from window_bounds import bounds, queue_bounds


def request_clock(replay, assembled, gateway_log):
    routes=index(load(assembled/"routes.jsonl"))
    clients=index(load(replay/"client.jsonl"))
    before=json.loads((replay.parent/"clock-before.json").read_text())["probes"]
    after=json.loads((replay.parent/"clock-after.json").read_text())["probes"]
    low=before[-1]["server_us"]
    high=after[-1]["server_us"]
    first=index([e for e in rows_from(gateway_log) if e["event"]=="first_content" and low<=e["server_us"]<=high])
    earlier=[]
    later=[]
    for probe in before+load(replay/"window-probes.jsonl")+after:
        if "server_us" in probe:
            earlier.append((probe["end_us"],probe["server_us"]))
            later.append((probe["start_us"],probe["server_us"]))
    for rid,c in clients.items():
        if rid in routes and c.get("send_us") is not None:
            later.append((c["send_us"],routes[rid]["server_us"]))
        if rid in first and c["chunks"]:
            earlier.append((c["chunks"][0]["at_us"],first[rid]["server_us"]))
    # At any WSL instant, already-received observations give a lower bound
    # on the server clock. Not-yet-sent observations give an upper bound.
    earlier.sort()
    later.sort()
    times_lo=[x[0] for x in earlier]
    times_hi=[x[0] for x in later]
    lo_values=[x[1] for x in earlier]
    hi_values=[x[1] for x in later]
    for i in range(1,len(lo_values)):
        lo_values[i]=max(lo_values[i-1],lo_values[i])
    for i in reversed(range(len(hi_values)-1)):
        hi_values[i]=min(hi_values[i],hi_values[i+1])
    def bracket(timestamp):
        i=bisect_right(times_lo,timestamp)-1
        j=bisect_left(times_hi,timestamp)
        if i<0 or j==len(times_hi) or lo_values[i]>hi_values[j]:
            raise ValueError("missing or inconsistent causal clock bounds")
        return lo_values[i],hi_values[j]
    return routes,clients,first,bracket


def causal_window(replay, assembled, gateway_log):
    routes,clients,first,bracket=request_clock(replay,assembled,gateway_log)
    score=json.loads((assembled/"score.json").read_text())
    meta=json.loads((replay/"client-meta.json").read_text())
    target=meta["origin_us"]+round(score["window_start_s"]*1e6)
    edges=[]
    for timestamp,name in [(target,"start_edge"),(target+round(score["window_duration_s"]*1e6),"stop_edge")]:
        lower,upper=bracket(timestamp)
        original=score[name]
        if lower<original["lower_us"] or upper>original["upper_us"]:
            raise ValueError("causal envelope must be contained within the original clock-probe bounds")
        edges.append(dict(lower_us=lower,upper_us=upper))
    start,stop=edges
    return dict(client_run_id=score["client_run_id"],clock=meta["clock"],source="probe and traffic causality audit",
        original_duration_bounds_s=score["server_window_duration_bounds_s"],start_edge=start,stop_edge=stop,
        probe_clock_score=str(assembled/"score.json"),gateway_log=str(gateway_log),
        client_records=len(clients),routes=len(routes),first_content_records=len(first),
        queue_edge_bounds=queue_bounds(start,stop,load(assembled/"queue.jsonl"),score["planned"]/score["window_duration_s"]),
        **bounds(start,stop,rows_from(assembled/"tokens.jsonl")))


def causal_parts(replay, assembled, gateway_log):
    routes,clients,first,bracket=request_clock(replay,assembled,gateway_log)
    tokens=index(load(assembled/"tokens.jsonl"))
    selected=index(load(assembled/"per-request.jsonl"))
    for rid,row in selected.items():
        c=clients.get(rid,{})
        if (rid not in first or rid not in tokens or not tokens[rid]["token_times_us"] or
                not c.get("chunks") or c["send_us"] is None):
            continue
        send=c["send_us"]
        visible=c["chunks"][0]["at_us"]
        gate=routes[rid]["server_us"]
        commit=tokens[rid]["token_times_us"][0]
        forward=first[rid]["server_us"]
        send_lo,send_hi=bracket(send)
        vis_lo,vis_hi=bracket(visible)
        if not gate<=commit<=forward:
            raise ValueError(f"server events out of order for {rid}")
        yield dict(request_id=rid,replica=routes[rid]["replica"],passed=row["passes"],visible_ttft_us=visible-send,
                   send_to_gateway_bounds_us=[max(0,gate-send_hi),gate-send_lo],
                   gateway_to_first_commit_us=commit-gate,first_commit_to_gateway_content_us=forward-commit,
                   gateway_to_visible_bounds_us=[max(0,vis_lo-forward),vis_hi-forward])


def main(a):
    if a.gateway:
        if a.window:
            print(json.dumps(causal_window(a.replay,a.assembled,a.gateway),indent=2))
            return
        for row in causal_parts(a.replay,a.assembled,a.gateway):
            print(json.dumps(row))
        return
    rs=index(load(a.assembled/"routes.jsonl"))
    ts=index(load(a.assembled/"tokens.jsonl"))
    summary=json.loads((a.assembled/"score.json").read_text())
    lo=summary["offset_lower_us"]
    hi=summary["offset_upper_us"]
    rows=[]
    for c in load(a.replay/"client.jsonl"):
        rid=c["request_id"]
        if rid not in rs or rid not in ts or not c["chunks"] or not ts[rid]["token_times_us"]:
            continue
        t=ts[rid]["token_times_us"][0]
        send=c["send_us"]
        gateway=rs[rid]["server_us"]
        visible=c["chunks"][0]["at_us"]
        rows.append({"request_id":rid,"visible_ttft_us":visible-send,"gate_to_first_commit_us":t-gateway,
                     "send_to_gate_lower_us":max(0,gateway-(send+hi)),
                     "send_to_gate_upper_us":gateway-(send+lo),
                     "commit_to_visible_lower_us":max(0,visible+lo-t),
                     "commit_to_visible_upper_us":visible+hi-t})
    for r in sorted(rows,key=lambda r:r["visible_ttft_us"],reverse=True):
        print(json.dumps(r))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay",type=Path)
    p.add_argument("assembled",type=Path)
    p.add_argument("--gateway",type=Path,help="full gateway log for causally bracketed steady windows")
    p.add_argument("--window",action="store_true",help="audit the two window boundaries independently of the primary scoring protocol")
    args=p.parse_args()
    if args.window and not args.gateway:
        p.error("--window requires --gateway")
    main(args)
