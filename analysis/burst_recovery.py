"""Measure burst backlog, drain and observed return to a quiet gateway."""
import argparse
import json
from pathlib import Path


def read(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def measure(assembled, gateway, client):
    routes = {r["request_id"]:r["server_us"] for r in read(assembled/"routes.jsonl")}
    if not routes:
        raise ValueError("no matched admissions")
    begin, last = min(routes.values()), max(routes.values())
    active=set()
    peak=0
    drained=None
    for row in read(gateway):
        ts=row["server_us"]
        if ts<begin:
            continue
        rid=row.get("request_id")
        if row["event"]=="route":
            if routes.get(rid)!=ts:
                break
            active.add(rid)
            peak=max(peak,len(active))
        elif row["event"]=="end" and rid in active:
            active.remove(rid)
            if not active and ts>=last:
                drained=ts
                break
    quiet=previous=confirmation=None
    for row in read(gateway):
        ts=row["server_us"]
        if ts<last:
            continue
        if row["event"]=="route" and ts!=last:
            break
        if row["event"]!="sample":
            continue
        replicas=row["replicas"]
        fresh=all(0<=ts-r["sample_us"]<=2_000_000 and "num_requests_waiting" in r["metrics"] for r in replicas)
        waiting=sum(r["metrics"].get("num_requests_waiting",0) for r in replicas)
        outstanding=sum(r["active"]+r["pending_requests"] for r in replicas)
        if not fresh or waiting>1 or outstanding>1:
            quiet=None
        elif quiet is None or (previous and ts-previous>2_000_000):
            quiet=ts
        if quiet is not None and ts-quiet>=3_000_000:
            confirmation=ts
            break
        previous=ts
    obs=list(read(client))
    terminal=max(r["end_us"] for r in obs)
    last_plan=max(r["scheduled_us"] for r in obs)
    return dict(admitted=len(routes),wsl_records=len(obs),gateway_peak_outstanding=peak,
                last_route_to_last_gateway_end_s=(drained-last)/1e6 if drained is not None else None,
                wsl_last_planned_to_last_termination_s=(terminal-last_plan)/1e6,
                quiet_onset_after_last_route_s=(quiet-last)/1e6 if confirmation else None,
                quiet_confirmed_after_last_route_s=(confirmation-last)/1e6 if confirmation else None,
                definition="Entire gateway waiting and outstanding both <=1 for >=3s of fresh observations, no gap >2s; stop at next unrelated admission.",
                quiet_status="observed" if confirmation else "unconfirmed before next admission or log end")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("assembled",type=Path)
    p.add_argument("gateway",type=Path)
    p.add_argument("client",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(measure(a.assembled,a.gateway,a.client),indent=2)+"\n")
