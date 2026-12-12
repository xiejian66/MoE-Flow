"""Use otherwise unfillable time only for separate, unscored likelihood diagnostics."""
from contextlib import contextmanager
from datetime import datetime
import fcntl
import hashlib
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import time

from budget_run import ROOT,RUNS,read,verify_sources
from evidence_io import publish
from layout import launch,stop
from paired_rounds import until_free,verify_tunnel
sys.path.insert(0,str(ROOT/"eval"))
from full_quality import retryable
from score import load,index


@contextmanager
def bounded(until):
    """Interrupt a sticky launch or NLL client in time to run layout.stop()."""
    left=until-time.time()
    if left<=0:
        raise TimeoutError("supplementary time exhausted")
    def expired(signum,frame):
        raise TimeoutError("time reserved for server release")
    old=signal.signal(signal.SIGALRM,expired)
    try:
        signal.setitimer(signal.ITIMER_REAL,left)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,old)


def missing(label, digest):
    split,n={"B":("development",99),"A1":("validation",28)}[label]
    root=RUNS/f"heldout-{digest[:8]}-{label}-t1-quality"
    plan=RUNS/"frozen-01/quality-inputs"/f"{split}.jsonl"
    saved=read(root/"full-summary.json")
    if (saved["config"]["contract_sha256"]!=digest or
            hashlib.sha256(plan.read_bytes()).hexdigest()!=saved["manifest_sha256"][split]):
        raise ValueError("inconsistent question set")
    items=index(load(plan))
    replies=index(load(root/split/"nll-quality-merged.jsonl"))
    if items.keys()!=replies.keys():
        raise ValueError("missing attempt record")
    subset={k:items[k] for k in items if replies[k].get("nll_sum") is None}
    if len(subset)!=n or not all(retryable(replies[k],"nll") for k in subset):
        raise ValueError("expected only documented transport failures")
    return split,subset,replies


def check(label,digest,out):
    split,subset,replies=missing(label,digest)
    if index(load(out/"manifest.jsonl"))!=subset:
        raise ValueError("different subset")
    current=index(load(out/"nll.jsonl"))
    if current.keys()-subset.keys():
        raise ValueError("extra response")
    good=0
    for key,entry in current.items():
        if any(entry[field]!=replies[key][field] for field in
               ("prefix_sha256","body_sha256","answer_ids","doc_id","engine_request_id")):
            raise ValueError("input, prefix or reference answer changed")
        if "nll_sum" in entry:
            values=entry["reference_logprobs"]
            if (not values or len(values)!=len(entry["answer_ids"]) or
                    not all(math.isfinite(t) for t in values) or -sum(values)!=entry["nll_sum"]):
                raise ValueError("incorrect summed likelihood")
            good+=1
    return dict(label=label,split=split,planned=len(subset),records=len(current),
                observed=good,scope="supplementary_development_only")


def collect(label,contract,digest,until):
    split,subset,_=missing(label,digest)
    out=RUNS/f"likelihood-tail-{digest[:12]}"/label
    tag=f"heldout-{digest[:8]}-likelihood-{label}"
    service=RUNS/tag
    if out.exists() or service.exists():
        raise FileExistsError("the one diagnostic attempt already exists")
    with bounded(until-60):
        verify_sources(contract)
        until_free()
    out.mkdir(parents=True)
    raw="".join(json.dumps(item,ensure_ascii=False)+"\n" for item in subset.values())
    publish(out/"manifest.jsonl",raw.encode("utf8"))
    cfg=dict(contract["variants"][label],run_id=tag,contract_sha256=digest)
    try:
        with bounded(until-60):
            launch(cfg,service)
            verify_tunnel(contract)
        with bounded(until), (RUNS/".network-io.lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            marker=RUNS/".timing-active"
            if marker.exists() or time.time()>=until-60:
                raise RuntimeError("no room for the remaining observations")
            marker.write_text(str(out.resolve())+"\n")
            try:
                argv=[sys.executable,"-B","eval/nll.py",str(out/"manifest.jsonl"),"--model","qwen",
                    "--workers",str(contract["server_budget"]["nll_workers"]),
                    "--timeout",str(contract["quality_protocol"]["timeout"]),"--out",str(out/"nll.jsonl")]
                publish(out/"command.json",(json.dumps(argv)+"\n").encode())
                subprocess.run(argv,cwd=ROOT,check=True,timeout=max(1,until-time.time()))
            finally:
                marker.unlink(missing_ok=True)
    finally:
        if (service/"layout.json").exists():
            stop(service)
            (service/"stopped").touch()
    result=check(label,digest,out)
    publish(out/"summary.json",(json.dumps(result,indent=2)+"\n").encode())
    print(result,flush=True)


def main():
    cfg=read(RUNS/"server-budget-1212/tail-likelihood.json")
    file=RUNS/"frozen-01/contract.json"
    if Path.cwd()!=ROOT or hashlib.sha256(file.read_bytes()).hexdigest()!=cfg["contract_sha256"]:
        raise ValueError("wrong project or study")
    contract=read(file)
    b=contract["server_budget"]
    until=datetime.fromisoformat(b["server_until"]).timestamp()-480
    closed=read(file.parent/"server-budget-summary.json")
    if closed["contract_sha256"]!=cfg["contract_sha256"] or time.time()<=datetime.fromisoformat(b["collect_by"]).timestamp()-930:
        raise RuntimeError("primary rotation has priority")
    with (RUNS/".dev-layouts.lock").open("a") as dev,(RUNS/".client-queue.lock").open("a") as queue:
        for f in (dev,queue):
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (RUNS/".timing-active").exists() or (RUNS/".collection-complete").exists():
            raise RuntimeError("session already closed or busy")
        for label in cfg["order"]:
            if until-time.time()>=cfg["minimum_remaining_seconds_before_2219"][label]:
                collect(label,contract,cfg["contract_sha256"],until)


if __name__=="__main__":
    main()
