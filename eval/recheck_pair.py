"""Audit an interrupted pressure replay alongside a separate equal-plan diagnostic."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from full_progress import full_progress
from score import index, load


def read(path):
    return json.loads(path.read_bytes())


def save(path,obj):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n")
    temp.replace(path)


def counts(rows):
    return dict(planned=len(rows),ws_success=sum(r["status"]=="success" for r in rows),
        ws_partial_failure=sum(r["status"]!="success" and r["visible_blocks"]>0 for r in rows),
        ws_errors=dict(Counter(r["error_type"] for r in rows if r["status"]!="success")),
        admitted=sum(r["admitted"] for r in rows),terminal=sum(r["engine_finished"] is not None for r in rows),
        engine_reasons=dict(Counter(r["engine_finished"] for r in rows if r["engine_finished"] is not None)),
        outcomes=dict(Counter(r["outcome"] for r in rows)))


def audit(run,intent):
    engine=run/"engine"
    replay=run/"replay"
    meta=read(replay/"client-meta.json")
    score=read(engine/"score.json")
    plan=Path(meta["command"][1])
    if (hashlib.sha256(plan.read_bytes()).hexdigest()!=intent["sha256"] or score["manifest_sha256"]!=intent["sha256"]
            or meta["manifest_sha256"]!=intent["sha256"] or meta["timeout_s"]!=intent["timeout_s"]
            or score["client_run_id"]!=run.name):
        raise ValueError(f"recovery changed request contract: {run}")
    planned=index(load(plan))
    clients=index(load(replay/"client.jsonl"))
    routes=index(load(engine/"routes.jsonl"))
    tokens=index(load(engine/"tokens.jsonl"))
    selected=index(load(engine/"per-request.jsonl"))
    if (clients.keys()!=planned.keys() or not routes.keys()<=planned.keys() or not tokens.keys()<=planned.keys()
            or len(selected)!=score["planned"]):
        raise ValueError(f"unexpected replay cohort in {run}")
    rows=[]
    for key in planned:
        c=clients[key]
        t=tokens.get(key)
        if c["scheduled_us"]-meta["origin_us"]!=planned[key]["arrival_offset_us"]:
            raise ValueError(f"arrival time changed for {key}")
        if c["status"]=="success":
            if not t or len(t["token_ids"])!=c["usage"]["completion_tokens"]:
                raise ValueError(f"successful client missing committed tokens: {run}/{key}")
            outcome="client_complete"
        elif key not in routes:
            outcome="engine_without_route" if t else "not_observed_at_gateway"
        elif not t:
            outcome="admitted_without_terminal"
        else:
            outcome="client_failure_engine_"+t["finish_reason"]
        rows.append(dict(request_id=key,measured=key in selected,status=c["status"],
            error_type=(c.get("error") or c["status"]).split(":",1)[0] if c["status"]!="success" else None,
            visible_blocks=len(c["chunks"]),admitted=key in routes,
            engine_finished=t["finish_reason"] if t else None,engine_tokens=len(t["token_ids"]) if t else None,outcome=outcome))
    measured=counts([r for r in rows if r["measured"]])
    if measured["ws_success"]!=score["success"]:
        raise ValueError("client completion count differs")
    return dict(run_id=run.name,first_us=read(run/"clock-before.json")["probes"][-1]["server_us"],
                last_us=read(run/"clock-after.json")["probes"][-1]["server_us"],
                passes=score["passes"],send_valid=score["send_valid"],matched_engine=score["matched_engine"],
                drain_confirmed=score["drain_confirmed"],all_requests=counts(rows),measurement=measured,by_id=rows)


def compare(retry):
    intent=read(retry/"reconnect.json")
    base=retry.parent/intent["original"]
    if retry.name!=intent["diagnostic"] or read(base/"schedule.json")!=read(retry/"schedule.json"):
        raise ValueError("different schedules or diagnostic ID")
    a,b=(audit(r,intent) for r in (base,retry))
    if a["last_us"]>=b["first_us"]:
        raise ValueError("overlapping time windows")
    return dict(intent=intent,original=a,diagnostic=b)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--original",action="store_true",help="audit only the interrupted replay")
    args=p.parse_args()
    engine=args.run/"engine"
    if args.original:
        meta=read(args.run/"replay/client-meta.json")
        result=audit(args.run,dict(sha256=meta["manifest_sha256"],timeout_s=meta["timeout_s"]))
        save(engine/"interruption-audit.json",result)
        print(json.dumps(result["measurement"]))
        raise SystemExit(0)
    result=compare(args.run)
    save(engine/"reconnect-audit.json",result)
    save(engine/"full-engine-progress.json",full_progress(engine))
    print(json.dumps({k:result[k]["measurement"] for k in ("original","diagnostic")}))
