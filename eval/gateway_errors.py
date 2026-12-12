"""Link measured WSL HTTP failures to gateway decisions, upstream errors and token records."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from score import index, load, rows_from


def audit(run,gateway):
    engine=run/("assembled" if (run/"assembled/score.json").is_file() else "engine")
    base=run/"measure" if (run/"measure/replay").is_dir() else run
    replay=base/"replay" if (base/"replay").is_dir() else base
    score=json.loads((engine/"score.json").read_bytes())
    if score["client_run_id"]!=run.name or score["manifest_sha256"]!=json.loads((replay/"client-meta.json").read_bytes())["manifest_sha256"]:
        raise ValueError("score and raw replay identities differ")
    measured=index(load(engine/"per-request.jsonl"))
    clients=index(load(replay/"client.jsonl"))
    routes=index(load(engine/"routes.jsonl"))
    tokens=index(load(engine/"tokens.jsonl"))
    first=json.loads((base/"clock-before.json").read_bytes())["probes"][-1]["server_us"]
    last=json.loads((base/"clock-after.json").read_bytes())["probes"][-1]["server_us"]
    failures={rid:c for rid,c in clients.items() if rid in measured and (c.get("http_status") or 0)>=400}
    raw=defaultdict(dict)
    for record in rows_from(gateway):
        rid=record.get("request_id")
        event=record["event"]
        if rid in failures and first<=record["server_us"]<=last and event in ("route","transport_error","end"):
            if event in raw[rid]:
                raise ValueError(f"duplicate {event} for {rid}")
            raw[rid][event]=record
    details=[]
    for rid,c in failures.items():
        if c["scheduled_us"]!=measured[rid]["planned_us"] or c["status"]!=measured[rid]["status"]:
            raise ValueError(f"client identity mismatch for {rid}")
        route,err,end=(raw[rid].get(k) for k in ("route","transport_error","end"))
        if route!=routes.get(rid):
            raise ValueError(f"route mismatch for {rid}")
        peer=next((r for r in route["snapshot"] if r["name"]==route["replica"]),{}) if route else {}
        text=err.get("error","") if err else ""
        errno=re.search(r"(?:OSError|ConnectionResetError)\((\d+),",text)
        details.append(dict(request_id=rid,wsl_http_status=c["http_status"],
            wsl_error=c.get("error"),replica=route.get("replica") if route else None,
            active_at_route=peer.get("active"),pending_at_route=peer.get("pending_requests"),
            route_us=route["server_us"] if route else None,transport_error_us=err["server_us"] if err else None,
            error=text or None,errno=int(errno[1]) if errno else None,
            end_us=end["server_us"] if end else None,upstream_status=end.get("upstream_status") if end else None,
            engine_terminal=rid in tokens))
    return dict(run_id=run.name,manifest_sha256=score["manifest_sha256"],gateway=str(gateway),
        first_us=first,last_us=last,planned=len(measured),http_failures=len(details),
        http_status_counts=dict(Counter(r["wsl_http_status"] for r in details)),
        errno_counts=dict(Counter(str(r["errno"]) if r["errno"] is not None else "unknown" for r in details)),
        with_route=sum(r["route_us"] is not None for r in details),
        with_engine_terminal=sum(r["engine_terminal"] for r in details),records=details)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("gateway",type=Path)
    args=p.parse_args()
    print(json.dumps(audit(args.run,args.gateway),indent=2,ensure_ascii=False))
