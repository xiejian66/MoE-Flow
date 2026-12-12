"""Check all same-ID FP8 long-32 terminals, including those outside the scored probe edges."""
import argparse
from collections import Counter
import json
from pathlib import Path

from score import index,load,rows_from


def audit(root):
    queue=root/"K1-triton-queue-01"
    service=root/"K1-pp2-ta-fp8-clean-01"
    gateway=root/"G15-static-K1-triton/routes.jsonl"
    windows=[]
    terminal=[]
    for name in ("raw-01","reconnect-01","reconnect-02"):
        run=root/f"K1-triton-fp8-{name}-kv-long32"
        meta=json.loads((run/"client-meta.json").read_text())
        lo,hi=(json.loads((run/f"clock-{n}.json").read_text())["probes"][-1]["server_us"] for n in ("before","after"))
        obs=index(load(run/"client.jsonl"))
        ids=set(obs)
        windows.append((run,lo,hi,meta,obs))
    if any(set(w[-1])!=ids or w[3]["manifest_sha256"]!=windows[0][3]["manifest_sha256"] or
           w[3]["timeout_s"]!=120 for w in windows) or len(ids)!=32:
        raise ValueError("different ID set, manifest or timeout")
    if any(b[1]<=a[2] for a,b in zip(windows,windows[1:])):
        raise ValueError("overlapping FP8 tests")
    for path in service.glob("tokens-*.jsonl"):
        terminal.extend(r for r in rows_from(path) if r["request_id"] in ids)
    events=[r for r in rows_from(gateway) if r.get("request_id") in ids and r["server_us"]>=windows[0][1]]
    summary=[]
    for run,lo,hi,meta,obs in windows:
        admitted=index([r for r in events if lo<=r["server_us"]<=hi and r["event"]=="route"])
        commits=index([r for r in terminal if lo<=r["server_end_us"]<=hi])
        if any(r["replica"]!="aux" for r in admitted.values()):
            raise ValueError("unexpected assignment to the main group")
        details=[]
        for rid,request in obs.items():
            times=[r["at_us"] for r in request["chunks"]]
            token=commits.get(rid,{})
            details.append(dict(request_id=rid,status=request["status"],error=request.get("error"),
                client_last_content_after_plan_start_us=max(times)-meta["origin_us"] if times else None,
                admitted_us=admitted.get(rid,{}).get("server_us"),terminal_us=token.get("server_end_us"),
                committed_tokens=len(token.get("token_ids",[])),finish_reason=token.get("finish_reason")))
        summary.append(dict(run_id=run.name,manifest_sha256=meta["manifest_sha256"],timeout_s=meta["timeout_s"],
            first_us=lo,last_us=hi,planned=len(obs),admitted=len(admitted),terminal_records=len(commits),
            client_statuses=dict(Counter(r["status"] for r in obs.values())),
            terminal_reasons=dict(Counter(r["finish_reason"] for r in commits.values())),
            missing_terminal_after_admission=sorted(admitted.keys()-commits.keys()),by_id=details))
    outside=[dict(request_id=r["request_id"],server_end_us=r["server_end_us"]) for r in terminal
             if not any(lo<=r["server_end_us"]<=hi for _,lo,hi,_,_ in windows)]
    return dict(service=str(service),gateway=str(gateway),windows=summary,
                records_in_whole_clean_service=len(terminal),terminal_records_outside_all_windows=outside)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs"))
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    report=audit(args.root)
    args.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps([{k:v for k,v in r.items() if k not in ("by_id","manifest_sha256","first_us","last_us")}
                      for r in report["windows"]]))
    print("Outside recorded windows",len(report["terminal_records_outside_all_windows"]))
