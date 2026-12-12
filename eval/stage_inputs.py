"""Check that stage-fitting samples reached their intended replica as isolated requests."""
import argparse
from collections import Counter
import json
from pathlib import Path
from score import index,load,rows_from


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("gateway",type=Path)
    p.add_argument("--replica",choices=["aux","main"],default="aux")
    a=p.parse_args()
    plan=index(load(a.manifest))
    obs=index(load(a.run/"client.jsonl"))
    start=json.loads((a.run/"clock-before.json").read_text())["probes"][-1]["server_us"]
    stop=json.loads((a.run/"clock-after.json").read_text())["probes"][0]["server_us"]
    routes=index([r for r in rows_from(a.gateway) if r["event"]=="route" and start<=r["server_us"]<=stop])
    if set(plan)!=set(routes) or set(plan)!=set(obs):
        raise ValueError("planned requests, actual sends and real admissions differ")
    rows=[]
    last_end=0
    for rid,req in plan.items():
        c=obs[rid]
        route=routes[rid]
        usage=c.get("usage",{})
        if (c["dispatch_us"]<last_end or c["status"]!="success" or route["replica"]!=a.replica or
            usage.get("prompt_tokens")!=req["input_tokens"] or usage.get("completion_tokens")!=2):
            raise ValueError(f"serial calibration mismatch for {rid}")
        last_end=c["end_us"]
        rows.append(dict(request_id=rid,input_tokens=req["input_tokens"],replica=route["replica"],
                         admitted_us=route["server_us"],client_ttft_us=c["chunks"][0]["at_us"]-c["send_us"]))
    print(json.dumps(dict(samples=len(rows),replica=a.replica,input_counts=dict(Counter(r["input_tokens"] for r in rows)),
                          serial=True,requests=rows),indent=2))
