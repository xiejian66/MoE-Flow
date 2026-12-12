"""Assemble a completed pressure-window run once its raw service records have reached WSL."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from score import index, load, rows_from

ROOT=Path(__file__).resolve().parents[1]


def main(a):
    schedule=json.loads((a.run/"schedule.json").read_text())
    client=a.run/"replay"
    meta=json.loads((client/"client-meta.json").read_text())
    score_config=json.loads((client/"score.json").read_text())
    manifest=Path(meta["command"][1])
    observations=index([dict(request_id=r["request_id"],status=r["status"],usage=r.get("usage",{}))
                        for r in rows_from(client/"client.jsonl")])
    first=json.loads((a.run/"clock-before.json").read_text())["probes"][-1]["server_us"]
    last=json.loads((a.run/"clock-after.json").read_text())["probes"][-1]["server_us"]
    started=time.monotonic()
    sync_attempts=0
    next_sync=started+a.sync_after_s if a.sync_after_s is not None else None
    deadline=started+a.wait_s
    while True:
        tokens=sorted(p for service in a.services for p in service.glob("tokens-*.jsonl"))
        steps=sorted(p for service in a.services for p in service.glob("steps-*.jsonl"))
        recovered={r["request_id"]:len(r["token_ids"]) for p in tokens for r in rows_from(p)
                   if first<=r["server_end_us"]<=last and r["request_id"] in observations}
        latest=max((r["server_us"] for r in rows_from(a.gateway)),default=0) if a.gateway.exists() else 0
        missing=[rid for rid,c in observations.items() if c["status"]=="success" and
                 recovered.get(rid)!=c["usage"]["completion_tokens"]]
        if latest>=last and not missing and steps:
            break
        now=time.monotonic()
        if next_sync is not None and now>=next_sync and sync_attempts<3:
            sync_attempts+=1
            with (a.run/"archive-sync.log").open("a") as output:
                print(f"archive attempt {sync_attempts}: gateway through {latest}, need {last}, "
                      f"successful records missing {len(missing)}",file=output,flush=True)
                done=subprocess.run(["bash",ROOT/"ops/recover.sh"],stdout=output,stderr=subprocess.STDOUT)
                print(f"archive process exit {done.returncode}",file=output,flush=True)
            # Archive transfer may wait behind the next WSL timing lock.
            ended=time.monotonic()
            deadline=max(deadline+(ended-now),ended+(a.wait_s if sync_attempts==1 else 0))
            next_sync=ended+30
            continue
        if now>=deadline:
            raise RuntimeError(f"archive incomplete: latest gateway {latest}, need {last}; "
                               f"{len(missing)} successful requests unmatched, {len(steps)} step files")
        time.sleep(8)
    out=a.run/"engine"
    subprocess.run([sys.executable,ROOT/"eval/assemble.py",manifest,client,"--clock",a.run/"clock-before.json",
                    "--clock-after",a.run/"clock-after.json","--gateway-log",a.gateway,"--tokens",*tokens,
                    "--steps",*steps,"--start-s",str(schedule["warmup_s"]),"--duration-s",str(schedule["window_duration_s"]),
                    "--lag-limit-ms",str(score_config["lag_limit_ms"]),"--out",out],check=True)
    with (out/"kv-baseline.json").open("x") as f:
        subprocess.run([sys.executable,ROOT/"eval/kv_baseline.py",out],check=True,stdout=f)
    with (out/"transport-audit.json").open("x") as f:
        subprocess.run([sys.executable,ROOT/"eval/transport_audit.py",client,out],check=True,stdout=f)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--gateway",type=Path,required=True)
    p.add_argument("--services",nargs="+",type=Path,required=True)
    p.add_argument("--wait-s",type=float,default=0)
    p.add_argument("--sync-after-s",type=float,help="once request the existing locked archive collection if records still lag")
    args=p.parse_args()
    if args.sync_after_s is not None and not 0<=args.sync_after_s<=args.wait_s:
        p.error("archive sync threshold must be between zero and the wait limit")
    main(args)
