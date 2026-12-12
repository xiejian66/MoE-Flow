"""Compare warmed unprofiled and profiled real model waves on a single engine PID."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def wave(engine, client):
    checks = json.loads((client/"checked-client.json").read_bytes())
    ids = set(checks["verified_client_ids"])
    begin, end = checks["server_begin_us"], checks["server_end_us"]
    tokens = {r["request_id"]:r for f in engine.glob("tokens-*.jsonl") for r in lines(f)
              if r["request_id"] in ids and begin<=r["server_end_us"]<=end}
    if set(tokens)!=ids:
        raise ValueError(f"incomplete server outputs: {client}")
    prefix = {f"chatcmpl-{rid}-":rid for rid in ids}
    counts = Counter()
    shapes = defaultdict(list)
    steps = {}
    prev = None
    for rec in lines(next((engine/"pp-rows").glob("pp-0-*.jsonl"))):
        if not begin<=rec["monotonic_us"]<=end:
            continue
        signature = []
        for rid,n in zip(rec["request_ids"],rec["scheduled_rows"],strict=True):
            key = next(k for p,k in prefix.items() if rid.startswith(p))
            signature.append((key,counts[key],n))
            counts[key]+=n
        args = tuple(map(tuple,rec["row_runs"]))
        if prev is not None:
            interval = rec["monotonic_us"]-prev
            shapes[args].append(interval)
            steps[tuple(signature),args] = interval
        prev = rec["monotonic_us"]
    timing = {rid:dict(first_us=r["token_times_us"][0],last_us=r["token_times_us"][-1],
                       tokens=len(r["token_ids"])) for rid,r in tokens.items()}
    span = max(r["last_us"] for r in timing.values())-min(r["first_us"] for r in timing.values())
    return checks,tokens,shapes,steps,dict(first_to_last_server_token_ms=span/1000,requests=timing)


def measure(engine, off, on):
    a,ta,sa,xa,da = wave(engine,off)
    b,tb,sb,xb,db = wave(engine,on)
    if a["input_sha256"]!=b["input_sha256"] or ta.keys()!=tb.keys():
        raise ValueError("profiler waves used different inputs")
    shared = sorted(sa.keys()&sb.keys())
    shapes = [{"row_runs":s,"sender_intervals_off":len(sa[s]),"sender_intervals_on":len(sb[s]),
               "off_median_us":median(sa[s]),"on_median_us":median(sb[s])} for s in shared]
    same = xa.keys()&xb.keys()
    deltas = [xb[k]-xa[k] for k in same]
    controls = [r for f in sorted((engine/"pp-rows").glob("profile-control-*.jsonl")) for r in lines(f)]
    def longest_gap(tokens):
        times=sorted(set(t for r in tokens.values() for t in r["token_times_us"]))
        lo,hi=max(zip(times,times[1:]),key=lambda pair:pair[1]-pair[0])
        return dict(left_us=lo,right_us=hi,gap_ms=(hi-lo)/1000)
    pauses=[longest_gap(ta),longest_gap(tb)]
    clipped=sorted((max(pauses[1]["left_us"]*1000,e["start_ns"]),min(pauses[1]["right_us"]*1000,e["end_ns"]))
                   for e in controls if e["event"]=="worker_stop_including_export_and_table")
    total=0
    end_ns=0
    for start,stop in clipped:
        if stop>max(start,end_ns):
            total+=stop-max(start,end_ns)
            end_ns=stop
    pauses[1]["overlap_with_union_of_worker_stop_ms"]=total/1e6
    stage_forward=[]
    for rank in (0,1):
        if {r["event"] for r in controls if r["rank"]==rank}!={"worker_start","worker_stop_including_export_and_table","chrome_trace_export"}:
            raise ValueError(f"incomplete worker profiler timing for rank {rank}")
        records=lines(next((engine/"pp-stage-events").glob(f"forward-{rank}-*.jsonl")))
        groups=[]
        active=set()
        start=next(e["end_ns"] for e in controls if e["rank"]==rank and e["event"]=="worker_start")
        stop=next(e["start_ns"] for e in controls if e["rank"]==rank and e["event"]=="worker_stop_including_export_and_table")
        for checks in (a,b):
            durations={}
            for rec in records:
                if checks["server_begin_us"]<=rec["host_begin_us"]<=checks["server_end_us"]:
                    ordered=tuple(sorted((next(i for i in checks["verified_client_ids"] if rid.startswith("chatcmpl-"+i+"-")),pos,n)
                                         for rid,pos,n in rec["schedule"]))
                    key=(ordered,rec["graph_mode"],rec["physical_rows"])
                    durations[key]=rec["forward_ms"]
                    if checks is b and start<=rec["host_begin_us"]*1000 and rec["host_end_us"]*1000<=stop:
                        active.add(key)
            groups.append(durations)
        matching=groups[0].keys()&groups[1].keys()
        captured=matching&active
        stage_forward.append(dict(rank=rank,available_steps=[len(g) for g in groups],matched=len(matching),
                                  median_matched_delta_ms=median(groups[1][k]-groups[0][k] for k in matching) if matching else None,
                                  matched_while_capturing=len(captured),capture_median_matched_delta_ms=median(groups[1][k]-groups[0][k] for k in captured) if captured else None,
                                  paired=[dict(request_offsets=k[0],graph_mode=k[1],physical_rows=k[2],off_ms=groups[0][k],on_ms=groups[1][k],on_during_capture=k in active)
                                          for k in sorted(matching)]))
    return dict(engine=str(engine), api_pid=int((engine/"serve.pid").read_text()),off=str(off),on=str(on),
                input_sha256=a["input_sha256"],server_token_windows=[da,db],common_shapes=shapes,
                common_ordered_request_offsets=len(same), median_matched_sender_interval_delta_us=median(deltas) if deltas else None,
                matched_intervals=[dict(request_offsets=k[0],row_runs=k[1],off_us=xa[k],on_us=xb[k]) for k in sorted(same)],
                same_output_ids=sum(ta[k]["token_ids"]==tb[k]["token_ids"] for k in ta), questions=len(ta),
                wsl_start_profile_roundtrip_ms=b["wsl_start_profile_roundtrip_ms"], wsl_stop_profile_roundtrip_ms=b["wsl_stop_profile_roundtrip_ms"],
                profiler_control=controls, stage_forward=stage_forward, largest_gap_between_any_server_output_tokens=pauses,
                scope="One fixed-order pair with worker row logging and CUDA forward events active in both waves; the auto-stop overlaps the profiled replay.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("engine","off","on","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(measure(a.engine,a.off,a.on),indent=2)+"\n",encoding="utf8")
