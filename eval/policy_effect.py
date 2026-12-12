"""Audit guarded-backlog choices on logged snapshots and across matched executions."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from score import index, load


def evaluate(guard,backlog,deadline):
    dirs={"guard":guard,"backlog":backlog,"deadline":deadline}
    scores={k:json.loads((d/"score.json").read_text(encoding="utf8")) for k,d in dirs.items()}
    if len({(s["manifest_sha256"],s["window_start_s"],s["window_duration_s"]) for s in scores.values()})!=1:
        raise ValueError("policy runs used different manifests or measurement windows")
    routed={k:index(load(d/"routes.jsonl")) for k,d in dirs.items()}
    scored={k:index(load(d/"per-request.jsonl")) for k,d in dirs.items()}
    if any(set(s)!=set(scored["guard"]) for s in scored.values()):
        raise ValueError("measured arrivals do not match")
    ids=set(scored["guard"])
    for admissions in routed.values():
        ids.update(admissions)
    details=[]
    for rid in sorted(ids):
        row=dict(request_id=rid,measured=rid in scored["guard"])
        for k in dirs:
            row[f"observed_{k}_replica"]=routed[k].get(rid,{}).get("replica")
            row[f"observed_{k}_passes"]=scored[k].get(rid,{}).get("passes")
        r=routed["guard"].get(rid)
        row.update(guard_decision=None,eligible_replicas=None,same_state_backlog=None,same_state_deadline=None,
                   recomputed_guard=None)
        if r:
            replica={p["name"]:p for p in r["snapshot"]}
            def least(names):
                return min(names,key=lambda n:(replica[n]["pending_prompt"],replica[n]["active"]))
            ranked=r.get("estimates",{})
            rule=r.get("guard_decision",r.get("fallback"))
            simple=least(replica)
            deadline_choice=min(replica,key=lambda n:ranked[n]) if ranked.keys()==replica.keys() else simple
            eligible=[]
            if r.get("fallback"):
                recomputed=simple
            else:
                limit=2000 if r["input_tokens"]<=2048 else 8000
                eligible=[n for n in replica if ranked[n][0]==ranked[n][1]==0 and ranked[n][2]<=limit]
                if eligible!=r["eligible_replicas"]:
                    raise ValueError(f"eligible replica mismatch: {rid}")
                recomputed=least(eligible) if eligible else deadline_choice
            if recomputed!=r["replica"]:
                raise ValueError(f"guard decision mismatch: {rid}")
            row.update(guard_decision=rule,eligible_replicas=" ".join(eligible),same_state_backlog=simple,
                       same_state_deadline=deadline_choice,recomputed_guard=recomputed)
        details.append(row)
    summary={}
    for scope,rows in [("all_admissions",[r for r in details if r["recomputed_guard"]]),
                       ("measurement_arrivals",[r for r in details if r["measured"]])]:
        group=dict(requests=len(rows),decisions=dict(Counter(r["guard_decision"] or "unrouted" for r in rows)),
                   eligible=dict(Counter(r["eligible_replicas"] or "none" for r in rows)))
        for k in ("backlog","deadline"):
            paired=[r for r in rows if r["observed_guard_replica"] and r[f"observed_{k}_replica"]]
            group[k]=dict(same_state_choices_different=sum(r["recomputed_guard"]!=r[f"same_state_{k}"] for r in rows if r["recomputed_guard"]),
                          observed_route_pairs=len(paired),observed_route_different=sum(r["observed_guard_replica"]!=r[f"observed_{k}_replica"] for r in paired))
            if scope=="measurement_arrivals":
                group[k].update(pass_gained=sum(r["observed_guard_passes"] and not r[f"observed_{k}_passes"] for r in rows),
                                pass_lost=sum(not r["observed_guard_passes"] and r[f"observed_{k}_passes"] for r in rows))
        summary[scope]=group
    with (guard/"guard-decisions.csv").open("w",encoding="utf8",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(details[0]))
        out.writeheader()
        out.writerows(details)
    (guard/"guard-summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("guard",type=Path)
    p.add_argument("backlog",type=Path)
    p.add_argument("deadline",type=Path)
    args=p.parse_args()
    evaluate(args.guard,args.backlog,args.deadline)
