"""Account for every planned request across WSL, gateway admission and engine commits."""
import argparse
from collections import Counter
import json
from pathlib import Path
from score import index, load


def summarize(rids,clients,routes,tokens):
    outcomes=Counter()
    errors=Counter()
    terminal=Counter()
    visible_failures=partial_tokens=0
    for rid in rids:
        c=clients.get(rid,{})
        engine=tokens.get(rid)
        status=c.get("status","missing")
        if status=="success":
            outcomes["client_completed"]+=1
        elif rid not in routes:
            outcomes["not_observed_at_gateway"]+=1
        elif engine is None:
            outcomes["admitted_without_engine_record"]+=1
        elif engine["finish_reason"]=="abort":
            outcomes["client_failed_with_engine_abort"]+=1
        else:
            outcomes["engine_finished_without_successful_client_stream"]+=1
        if engine:
            terminal[engine["finish_reason"]]+=1
        if status!="success":
            errors[(c.get("error") or status).split(":",1)[0]]+=1
            visible_failures+=bool(c.get("chunks"))
            if engine:
                partial_tokens+=len(engine["token_ids"])
    return dict(planned=len(rids),outcomes=dict(outcomes),failed_requests_with_visible_content=visible_failures,
                engine_tokens_of_client_failures=partial_tokens,client_errors=dict(errors),engine_finish_reasons=dict(terminal))


def audit(replay,engine):
    m=json.loads((replay/"client-meta.json").read_text())
    plan=index(load(Path(m["command"][1])))
    score=json.loads((engine/"score.json").read_text())
    obs=index(load(replay/"client.jsonl"))
    routes=index(load(engine/"routes.jsonl"))
    tokens=index(load(engine/"tokens.jsonl"))
    start=round(score["window_start_s"]*1e6)
    stop=start+round(score["window_duration_s"]*1e6)
    measured=[rid for rid,row in plan.items() if start<=row["arrival_offset_us"]<stop]
    return dict(client_run_id=score["client_run_id"],manifest=m["manifest_sha256"],all_requests=summarize(plan,obs,routes,tokens),
                measurement_arrivals=summarize(measured,obs,routes,tokens))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay",type=Path)
    p.add_argument("engine",type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.replay,a.engine),indent=2))
