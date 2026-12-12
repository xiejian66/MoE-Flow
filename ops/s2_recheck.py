"""A separate reverse-order S2 pair after link calibration, never used to promote a model."""
import csv
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from evidence_io import publish
from layout import ROOT,launch,stop
from paired_rounds import snapshot_tunnel,until_free,verify_tunnel

sys.path.insert(0,str(ROOT/"eval"))
from layout_evidence import ownership,score_suite
from layout_pair import budget_rows

RUNS=Path("runs")
PROTOCOL=RUNS/"S2-ep6-protocol"
OUT=RUNS/"S2-main-recheck-01"
SCHEDULE=RUNS/"dev-pressure-v1/r7p5"


def read(path):
    return json.loads(path.read_bytes())


def get_configs():
    plan=read(PROTOCOL/"recheck.json")
    schedule=read(SCHEDULE/"schedule.json")
    if (plan["order"]!=[64,1024] or plan["profile"]!="r7p5"
            or schedule["sha256"]!=plan["manifest_sha256"]
            or (schedule["warmup_s"],schedule["window_duration_s"])!=(30,60)):
        raise ValueError("unexpected S2 recheck schedule")
    configs={}
    for limit,name in [(64,"limited"),(1024,"control")]:
        cfg=read(PROTOCOL/f"{name}.json")
        cfg.pop("run_id")
        if cfg["group_env"]["ep6"]["MOE_S2_FIXED_PREFILL"]!=str(limit):
            raise ValueError("unexpected EP6 prefill limit")
        configs[limit]=cfg
    normal=deepcopy(configs[64])
    normal["group_env"]["ep6"]["MOE_S2_FIXED_PREFILL"]="1024"
    if normal!=configs[1024]:
        raise ValueError("S2 controls differ beyond the main prefill limit")
    return configs


def run(limit,config,transport):
    deployment=f"S2-recheck-cap{limit}-01"
    service=RUNS/deployment
    cfg=dict(config,run_id=deployment)
    dest=RUNS/f"S2-main{limit}-recheck-r7p5-pressure-01"
    score=dest/"replay/score.json"
    if service.exists():
        if read(service/"layout.json")!=cfg:
            raise ValueError("changed S2 layout")
    else:
        if dest.exists():
            raise RuntimeError("orphaned recheck measurement")
        until_free()
        verify_tunnel({"wsl_transport":transport})
        try:
            launch(cfg,service)
            verify_tunnel({"wsl_transport":transport})
            snapshot_tunnel(service,"before")
            subprocess.run([sys.executable,"client/window_round.py",SCHEDULE,dest,"--workload","development"],
                           check=True)
        finally:
            if (service/"layout.json").is_file():
                snapshot_tunnel(service,"after")
                time.sleep(3)
                stop(service)
    if not (service/"shutdown.json").is_file():
        stop(service)
    if not score.is_file() or not score.stat().st_size or not (dest/"clock-after.json").is_file():
        return dict(run_id=dest.name,closed=False,complete_for_latency=False),[]
    services={"main":RUNS/f"{deployment}-ep6","aux":RUNS/f"{deployment}-pp2"}
    marker=dict(run_id=dest.name,score=str(score),kind="pressure",sha256=hashlib.sha256(score.read_bytes()).hexdigest())
    window=score_suite(marker,RUNS/f"{deployment}-gateway/routes.jsonl",services)
    ownership([window],services)
    result=read(dest/"engine/score.json")
    budgets=list(budget_rows(dest.name,"r7p5",result,services["main"],limit))
    eligible=(len({b["pid"] for b in budgets})==6 and result["send_valid"] and result["matched_engine"]
              and result["drain_confirmed"] and result["success"]==result["planned"]==450)
    return dict(run_id=dest.name,closed=True,complete_for_latency=eligible,
                **{k:result.get(k) for k in ("planned","success","passes","send_valid","matched_engine",
                  "short_p95_ttft_us","p95_of_request_itl_p95_us","p95_of_request_chunk_p95_us",
                  "output_tokens_s","drain_confirmed")}),budgets


def main():
    if Path.cwd()!=ROOT:
        raise RuntimeError("use the project root in WSL")
    configs=get_configs()
    transport=read(RUNS/"WSL-model-transport-01/choice.json")
    with (RUNS/".client-queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (RUNS/".timing-active").exists() or (RUNS/"frozen-01/selection.json").is_file():
            raise RuntimeError("not an idle development slot")
        OUT.mkdir(exist_ok=True)
        rows=[]
        steps=[]
        for limit,cfg in configs.items():
            row,budget=run(limit,cfg,transport)
            rows.append(row)
            steps.extend(budget)
            print(json.dumps(row),flush=True)
        result=dict(transport=transport,controls=rows,complete_pair=all(r["complete_for_latency"] for r in rows))
        if steps:
            with (OUT/"budget-steps.csv").open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(steps[0]))
                w.writeheader()
                w.writerows(steps)
        publish(OUT/"summary.json",(json.dumps(result,indent=2)+"\n").encode())


if __name__=="__main__":
    main()
