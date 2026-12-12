"""Manually run one authorized development phase on the current B4 or S2 deployment."""
import argparse
from decimal import Decimal
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from capacity_bracket import bracket_summary
from drain import observe
from relative_rates import verdict

ROOT=Path(__file__).resolve().parents[1]
RUNS=Path("runs")
GROUPS=("pp01","pp23","pp45","pp67")
PROFILES=("k64","k128","r7p5","k256")
MODES=("B4-static","B4-backlog","S2-main1024","S2-main64")


def identity(tag, phase, gateway, services):
    b4=tag.startswith("B4-")
    names=GROUPS if b4 else ("main","aux")
    if len(services)!=len(names) or len(set(services))!=len(services):
        raise ValueError(f"supply one distinct service directory for each of {names}")
    if not all(re.fullmatch("[a-zA-Z0-9_-]+",s) for s in [gateway,*services]):
        raise ValueError("gateway and services must be run IDs")
    if b4 and any(not s.endswith("-"+n) for n,s in zip(names,services)):
        raise ValueError("B4 requires service IDs in pp01 pp23 pp45 pp67 order")
    if b4 and phase=="validation":
        raise ValueError("B4 already includes validation in the comparison phase")
    return dict(tag=tag,phase=phase,policy="static" if tag=="B4-static" else "backlog",
                gateway=gateway,services=dict(zip(names,services)))


def execute(job):
    tag=job["tag"]
    b4=tag.startswith("B4-")
    phase=job["phase"]
    queue=RUNS/f"{tag}-{phase}-queue-01"
    queue.mkdir(exist_ok=True)
    jobpath=queue/"job.json"
    if jobpath.exists():
        if json.loads(jobpath.read_text())!=job:
            raise ValueError("queued service identity changed")
    else:
        jobpath.write_text(json.dumps(job,indent=2)+"\n")
    if (queue/"drained.json").is_file():
        print("This deployment phase has already drained.")
        return

    def check_idle(label):
        path=queue/f"{label}-{time.time_ns()}.jsonl"
        if not observe(path,120):
            raise RuntimeError(f"missing drain evidence: {path}")
        receipt=json.loads(path.read_text().splitlines()[-1])
        state=receipt["state"]
        if state["policy"]!=job["policy"] or [r["name"] for r in state["replicas"]]!=list(job["services"]):
            raise ValueError(f"unexpected gateway configuration: {path}")
        return receipt

    def record(run,scorepath,kind):
        score=json.loads(scorepath.read_text())
        marker=queue/(run.name+".result.json")
        info=dict(run_id=run.name,kind=kind,score=str(scorepath),sha256=hashlib.sha256(scorepath.read_bytes()).hexdigest())
        if marker.exists() and info!=json.loads(marker.read_text()):
            raise ValueError(f"previous result differs: {marker}")
        if not marker.exists():
            marker.write_text(json.dumps(info,indent=2)+"\n")
        print(json.dumps({"run_id":run.name,**{k:score.get(k) for k in (
            "planned","passes","success","send_valid","questions_with_generation_and_nll") if k in score}}),flush=True)
        return score

    def dev(suite):
        validation=suite.startswith("validation-")
        prefix=tag+("-validation-01" if validation else "-raw-01")
        run=RUNS/f"{prefix}-{suite}"
        qa=suite=="validation-quality"
        score=run/("quality.json" if qa else "score.json")
        if not score.is_file() or not score.stat().st_size:
            subprocess.run(["flock","-x","runs/.network-io.lock","bash","client/dev_round.sh",prefix,suite],check=True)
        record(run,score,"quality" if qa else "development")

    def pressure(profile):
        schedule=RUNS/"dev-pressure-v1"/profile
        run=RUNS/f"{tag}-raw-{profile}-pressure-01"
        if not run.exists():
            subprocess.run([sys.executable,"client/window_round.py",schedule,run,"--workload","development"],check=True)
        if not (run/"replay/score.json").exists():
            subprocess.run([sys.executable,"eval/resume_window.py",schedule,run,gateway,*services],check=True)
        record(run,run/"replay/score.json","pressure")

    observed = {}

    def extended(rate):
        subprocess.run([sys.executable,"client/capacity_round.py",tag,rate,
                        "--gateway",gateway,"--services",*services],check=True)
        run=RUNS/(tag+"-clean-capacity-r"+rate.replace(".","p")+"-01")
        score=record(run,run/"engine/score.json","capacity")
        observed[Decimal(rate)] = verdict(score)
        return observed[Decimal(rate)] == 'passed'

    gateway=RUNS/job["gateway"]/"routes.jsonl"
    services=[RUNS/s for s in job["services"].values()]
    check_idle("initial")
    if phase=="compare":
        dev("mixed")
        dev("burst")
        for profile in (PROFILES[:1] if b4 else PROFILES):
            pressure(profile)
    if phase=="validation" or (phase=="compare" and b4):
        dev("validation-mixed")
        dev("validation-quality")
    if phase=="capacity":
        low=extended("0.5")
        upper=extended("1")
        if not (low or upper) and not extended("0.1"):
            extended("0.05")
        for rate in ('2.5', '5', '10'):
            if not extended(rate):
                break
        bracket = bracket_summary(observed)
        # Preserve the pre-refinement interval, even when the midpoint changes the ranking.
        controls = [json.loads((RUNS/'S1-backlog-capacity-bracket.json').read_bytes()), bracket]
        if not b4:
            winner = json.loads((RUNS/'B4-compare-01/capacity-choice.json').read_bytes())['chosen']
            path = RUNS/f'{winner}-capacity-queue-01/capacity-bracket.json'
            if path.is_file():
                controls.append(json.loads(path.read_bytes()))
        midpoints = sorted({item['common_midpoint_to_compare'] for item in controls
                            if item['common_midpoint_to_compare']}, key=Decimal)
        for rate in midpoints:
            if Decimal(rate) not in observed:
                extended(rate)
        bracket.update(paired_midpoints=midpoints, after_refinement=bracket_summary(observed))
        (queue/'capacity-bracket.json').write_text(json.dumps(bracket, indent=2)+'\n')
        if b4:
            for profile in PROFILES[1:]:
                pressure(profile)
    final=check_idle("final")
    tmp=queue/"drained.tmp"
    tmp.write_text(json.dumps(final)+"\n")
    tmp.replace(queue/"drained.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",choices=MODES)
    parser.add_argument("phase",choices=("compare","capacity","validation"))
    parser.add_argument("gateway")
    parser.add_argument("services",nargs="+")
    args=parser.parse_args()
    if Path.cwd()!=ROOT:
        parser.error("start from the package root")
    with (RUNS/".client-queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(identity(args.tag,args.phase,args.gateway,args.services))
