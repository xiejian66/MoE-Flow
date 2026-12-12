"""Run one distinctly labelled, post-outage BF16 recovery from an idle queue."""
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import time

from budget_run import ROOT, RUNS, call, main as continue_trials, read, verify_sources
from reserve_quality import check_release
from evidence_io import publish


def check_failure(folder):
    summary=read(folder/"full-summary.json")
    observed=summary["complete_observations"]
    if summary["all_200_observed"] or observed["questions_with_nll"]!=0:
        raise ValueError("not the zero-likelihood outage")
    if summary["unique_questions"]!=200 or observed["questions_with_generation"]!=25:
        raise ValueError("different outage case")
    for split, stats in summary["by_split"].items():
        root=folder/split
        attempts=[root/"nll.jsonl",*(root/f"retry-nll-{i}/nll.jsonl" for i in (1,2))]
        for path in attempts:
            entries=[json.loads(line) for line in path.read_bytes().splitlines()]
            if len(entries)!=stats["questions"] or any(
                    "nll_sum" in r or not r.get("error","").startswith("URLError:") for r in entries):
                raise ValueError("reference responses include non-transport errors")


def run():
    rule=RUNS/"server-budget-1212/quality-recheck.json"
    digest=read(rule)["contract_sha256"]
    path=RUNS/"frozen-01/contract.json"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError("wrong contract")
    contract=read(path)
    until=datetime.fromisoformat(contract["server_budget"]["collect_by"]).timestamp()
    if time.time()>=until or Path.cwd()!=ROOT:
        raise RuntimeError("closed budget or wrong working directory")
    with (RUNS/".dev-layouts.lock").open("a") as dev, (RUNS/".client-queue.lock").open("a") as queue:
        for f in (dev,queue):
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (RUNS/".timing-active").exists() or (RUNS/".collection-complete").exists():
            raise RuntimeError("not at an idle service boundary")
        ledger=read(RUNS/f"supplementary-{digest[:12]}/results.json")
        if ledger["contract_sha256"]!=digest or not {"A0","A1","B"}<=ledger["layouts"].keys():
            raise ValueError("original quality suites still pending")
        tag=f"heldout-{digest[:8]}-A0-t2"
        for prefix in ("formal","heldout","challenge"):
            for layout in RUNS.glob(f"{prefix}-{digest[:8]}-*/layout.json"):
                if layout.parent.name!=tag and not layout.parent.name.startswith(tag+"-restart"):
                    check_release(layout.parent)
        check_failure(RUNS/ledger["layouts"]["A0"]["quality"])
        folder=RUNS/f"{tag}-quality"
        if not (RUNS/tag/"recovered").exists() and (until-time.time()>=1080 or (RUNS/tag).exists()):
            verify_sources(contract)
            call("ops/heldout_service.py",path,"--sha256",digest,"--label","A0","--attempt","2")
        if (folder/"full-summary.json").exists():
            result=read(folder/"full-summary.json")
            if result["config"]["contract_sha256"]!=digest:
                raise ValueError("different reference protocol")
            entry=dict(contract_sha256=digest,kind="supplementary_transport_recovery",
                       rule_sha256=hashlib.sha256(rule.read_bytes()).hexdigest(),
                       original=ledger["layouts"]["A0"]["quality"],recovery=folder.name,
                       complete=result["complete_observations"])
            publish(rule.with_name("quality-recheck-result.json"),(json.dumps(entry,indent=2)+"\n").encode())
            print("RECOVERY",entry,flush=True)
    if time.time()<until:
        continue_trials()


if __name__=="__main__":
    run()
