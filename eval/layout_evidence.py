"""Recover one manually authorized layout phase and verify actual service ownership."""
import argparse
import bisect
from collections import Counter
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

from quality_routes import audit as quality_routes
from gateway_delivery import audit as gateway_delivery
from score import index, load, rows_from
from transport_audit import audit as transport


def save(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n")
    tmp.replace(path)


def wait_for_gate(gateway,receipt,wait_s):
    deadline=time.monotonic()+wait_s
    while True:
        if gateway.is_file():
            tail=subprocess.check_output(["tail","-n","1",gateway])
            if tail.strip() and json.loads(tail)["server_us"]>=receipt["state"]["server_us"]:
                return
        if time.monotonic()>=deadline:
            raise RuntimeError("the raw gateway archive has not reached the end of this replay")
        time.sleep(10)


def verify_gateway(job,path):
    args=shlex.split(path.read_text())
    actual=[args[i+1].split(",") for i,v in enumerate(args) if v=="--replica"]
    expected=[(s,str(18101+i)) for i,s in enumerate(job["services"])]
    if [(n,p) for n,p,w in actual]!=expected or args[args.index("--policy")+1]!=job["policy"]:
        raise ValueError(f"unexpected replicas, ports or admission policy in {path}")
    if job["tag"].startswith("B4-") and any(w!="1" for _,_,w in actual):
        raise ValueError("expected equal unit weights on B4")
    return actual


def score_suite(marker,gateway,services):
    score=Path(marker["score"])
    if hashlib.sha256(score.read_bytes()).hexdigest()!=marker["sha256"]:
        raise ValueError(f"raw result changed after scoring: {score}")
    run=Path("runs")/marker["run_id"]
    engine=run/"engine"
    replay=run/"replay" if (run/"replay").is_dir() else run
    meta=json.loads((replay/"client-meta.json").read_text())
    plan=Path(meta["command"][1])
    if hashlib.sha256(plan.read_bytes()).hexdigest()!=meta["manifest_sha256"]:
        raise ValueError(f"input manifest changed: {plan}")
    quality=marker["kind"]=="quality"
    first=json.loads((run/"clock-before.json").read_text())["probes"][-1]["server_us"]
    last=json.loads((run/("clock-quality-end.json" if quality else "clock-after.json")).read_text())["probes"][-1]["server_us"]
    if quality:
        q=quality_routes(plan,run,gateway)
        save(run/"quality-routes.json",q)
        assignments={}
        for row in q["rows"]:
            for suffix,field in (("","generation_replica"),("-nll","nll_replica")):
                if row[field]:
                    assignments[row["request_id"]+suffix]=row[field]
    else:
        if not (engine/"score.json").is_file():
            if replay==run:
                sources=[[p for s in services.values() for p in sorted(s.glob(pattern))]
                         for pattern in ("tokens-*.jsonl","steps-*.jsonl")]
                argv=["eval/recover_sweep.py",run.name,"--glob",run.name,"--gateway-log",gateway,
                      "--tokens",*sources[0],"--steps",*sources[1]]
            else:
                argv=["eval/recover_window.py",run,"--gateway",gateway,"--services",*services.values(),"--wait-s","240"]
            subprocess.run([sys.executable,*argv],check=True,stdout=subprocess.DEVNULL)
        if not (engine/"score.json").is_file():
            raise RuntimeError(f"archive not yet complete for {run}")
        routes=index(load(engine/"routes.jsonl"))
        assignments={rid:r["replica"] for rid,r in routes.items()}
        save(engine/"transport-audit.json",transport(replay,engine))
        save(engine/"gateway-delivery.json",gateway_delivery(replay,engine,gateway))
        if run.name.endswith("-burst"):
            from burst import replay as burst
            try:
                save(engine/"burst-recovery.json",burst(plan,replay,engine,gateway))
            except ValueError as exc:
                if "long arrivals were missing" not in str(exc):
                    raise
                save(engine/"burst-incomplete.json",dict(error=str(exc)))
        if replay!=run:
            from full_progress import full_progress
            save(engine/"full-engine-progress.json",full_progress(engine))
    return dict(run=run,first=first,last=last,routes=assignments,quality=quality,tokens={},
                planned=len(index(load(plan)))*(2 if quality else 1))


def ownership(windows,services,static=False):
    # All four B4 process groups write layout=pp2. Resolve them by service directory.
    windows.sort(key=lambda x:x["first"])
    if any(a["last"]>=b["first"] for a,b in zip(windows,windows[1:])):
        raise ValueError("overlapping replay clocks")
    starts=[w["first"] for w in windows]
    schedulers={}
    for name,service in services.items():
        for path in sorted(service.glob("steps-*.jsonl")):
            pid=int(path.stem.split("-")[-1])
            if pid in schedulers:
                raise ValueError(f"ambiguous PID {pid} between archived services")
            schedulers[pid]=name
        for path in sorted(service.glob("tokens-*.jsonl")):
            for row in rows_from(path):
                end=row["server_end_us"]
                j=bisect.bisect_right(starts,end)-1
                if j<0 or end>windows[j]["last"]:
                    continue
                w=windows[j]
                rid=row["request_id"]
                if rid in w["tokens"]:
                    raise ValueError(f"duplicate final record {w['run']}/{rid}")
                if w["routes"].get(rid)!=name:
                    raise ValueError(f"gateway and token source disagree for {w['run']}/{rid}: {path}")
                w["tokens"][rid]=row
    reports=[]
    for w in windows:
        engine=w["run"]/"engine"
        if static:
            labels=list(services)
            for rid,observed in w["routes"].items():
                slot=int.from_bytes(hashlib.sha256(rid.encode()).digest()[:8],"little")%len(labels)
                if labels[slot]!=observed:
                    raise ValueError(f"equal-weight static assignment mismatch: {rid}")
        step_counts=Counter()
        if not w["quality"]:
            assembled=index(load(engine/"tokens.jsonl"))
            if assembled!=w["tokens"]:
                raise ValueError(f"raw token events differ from the assembled copy: {w['run']}")
            steps=set()
            for row in rows_from(engine/"steps.jsonl"):
                key=(row["pid"],row["step"])
                if key in steps:
                    raise ValueError(f"duplicate logical scheduler step in {engine}: {key}")
                steps.add(key)
                step_counts[schedulers[row["pid"]]]+=1
        groups={}
        for name,source in services.items():
            ids=[rid for rid,group in w["routes"].items() if group==name]
            rows=[w["tokens"][rid] for rid in ids if rid in w["tokens"]]
            groups[name]=dict(service=str(source),admitted=len(ids),terminal_records=len(rows),
                committed_tokens=sum(len(r["token_ids"]) for r in rows),
                scheduler_steps=step_counts[name] if not w["quality"] else None)
        report=dict(run_id=w["run"].name,planned=w["planned"],admitted=len(w["routes"]),
                    terminal_records=len(w["tokens"]),groups=groups,
                    missing_terminal_ids=sorted(w["routes"].keys()-w["tokens"].keys()),
                    all_replicas_served=all(s["terminal_records"] for s in groups.values()))
        save((w["run"] if w["quality"] else engine)/"replica-ownership.json",report)
        reports.append(report)
    return reports


def main(queue,wait_s):
    job=json.loads((queue/"job.json").read_text())
    receipt=json.loads((queue/"drained.json").read_text())
    if not receipt.get("drained"):
        raise ValueError("replay has not drained")
    gateway=Path("runs")/job["gateway"]/"routes.jsonl"
    wait_for_gate(gateway,receipt,wait_s)
    replicas=verify_gateway(job,gateway.parent/"command.sh")
    services={n:Path("runs")/s for n,s in job["services"].items()}
    markers=sorted(queue.glob("*.result.json"))
    if not markers:
        raise ValueError("no scored replays in this phase")
    windows=[score_suite(json.loads(p.read_text()),gateway,services) for p in markers]
    reports=ownership(windows,services,job["policy"]=="static")
    hits={n:sum(r["groups"][n]["terminal_records"] for r in reports) for n in services}
    summary=dict(job=job,replicas=replicas,hits=hits,all_replicas_served=all(hits.values()),observations=reports)
    save(queue/"scored.json",summary)
    print(json.dumps(dict(queue=str(queue),suites=len(reports),terminal_counts=hits)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("queue",type=Path)
    p.add_argument("--wait-s",type=float,default=600)
    a=p.parse_args()
    main(a.queue,a.wait_s)
