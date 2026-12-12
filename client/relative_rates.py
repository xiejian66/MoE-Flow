"""Run only missing development windows at contract multiples of the fixed A1 calibration."""
import argparse
import csv
from decimal import Decimal
import fcntl
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from drain import observe

ROOT=Path(__file__).resolve().parents[1]
RUNS=Path("runs")
sys.path.insert(0,str(ROOT/"eval"))
from gateway_delivery import audit as delivery
from layout_evidence import ownership, save
from score import index, load

PP=("pp01","pp23","pp45","pp67")
LAYOUTS={"A1-reference":("static",("main",)), "A2-fd":("static",("ep7",)),
         "S1-fd":("backlog",("main","aux")), "B4-static":("static",PP), "B4-backlog":("backlog",PP),
         "S2-main1024":("backlog",("main","aux")), "S2-main64":("backlog",("main","aux"))}
BRACKET=RUNS/"A1-reference-capacity-bracket.json"
CONTRACT=RUNS/"development-contract.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp(rate):
    return format(rate.normalize(),"f").replace(".","p")


def durations(rate):
    # A multiple of the reduced denominator yields integral warmup and measured arrivals.
    fraction=Fraction(rate)
    unit=fraction.denominator
    warmup=((30+unit-1)//unit)*unit
    duration=max((200+unit-1)//unit,(24+fraction.numerator-1)//fraction.numerator)*unit
    return warmup,duration


def schedule(rate):
    folder=RUNS/"dev-capacity-v1"/("r"+stamp(rate))
    if not folder.exists():
        warmup,seconds=durations(rate)
        subprocess.run([sys.executable,"client/steady.py","--rate",format(rate,"f"),"--split","development",
                        "--warmup-s",str(warmup),"--duration-s",str(seconds),"--target-k",str(max(8,int(rate*256/10))),
                        "--out",folder],check=True,stdout=subprocess.DEVNULL)
    s=read(folder/"schedule.json")
    plan=folder/"manifest.jsonl"
    warmup,window=s["warmup_s"],s["window_duration_s"]
    if (Decimal(str(s["offered_rate"]))!=rate or s["split"]!="development" or s["input_cap"]!=128
            or s["output_cap"]!=256 or digest(plan)!=s["sha256"] or warmup<30 or window<200
            or s["arrivals"]["warmup"]!=warmup*rate or s["arrivals"]["window"]!=window*rate
            or s["arrivals"]["window"]<24):
        raise ValueError(f"unusable development schedule {folder}")
    rows=load(plan)
    if (len(index(rows))!=(warmup+window)*rate or any(
            r["arrival_offset_us"]!=round(i*1e6/float(rate)) or r["input_tokens"]>128 or r["max_tokens"]!=256
            for i,r in enumerate(rows))):
        raise ValueError(f"invalid steady input order or shape {folder}")
    return folder,s


def usable(s):
    return bool(s["send_valid"] and s.get("matched_engine") and s.get("drain_confirmed")
                and s["planned"]>=24 and s["server_window_duration_bounds_s"][0]>=180)


def verdict(s):
    if not usable(s):
        return "invalid"
    queue=s["queue_edge_bounds"]
    if s["pass_ratio"]<.95 or queue.get("certified_unstable"):
        return "failed"
    return "passed" if queue.get("certified_stable") is True else "unresolved"


def source():
    b=read(BRACKET)
    passed=[Decimal(k) for k,v in b["extended"].items() if v=="passed"]
    if not passed or max(passed)!=Decimal(b["highest_observed_pass"]):
        raise ValueError("no sustainable A1 calibration available")
    base=max(passed)
    anchor=RUNS/f"A1-reference-clean-capacity-r{stamp(base)}-01"/"engine/score.json"
    score=read(anchor)
    if verdict(score)!="passed" or schedule(base)[1]["sha256"]!=score["manifest_sha256"]:
        raise ValueError("A1 bracket and measured reference differ")
    factors=[Decimal(str(x)) for x in read(CONTRACT)["load_sweep_relative_to_measured_A1_lambda0"]]
    return dict(lambda0=str(base),calibration=str(BRACKET),calibration_sha256=digest(BRACKET),
                calibration_score=str(anchor),calibration_score_sha256=digest(anchor),
                development_contract_sha256=digest(CONTRACT),factors=[str(v) for v in factors])


def check_record(run,job,plan):
    engine=run/"engine"
    argv=read(engine/"assemble-command.json")
    gate=Path(argv[argv.index("--gateway-log")+1]).parent.name
    services={Path(p).parent.name for p in argv[argv.index("--tokens")+1:argv.index("--steps")]}
    s=read(engine/"score.json")
    if (s["client_run_id"]!=run.name or gate!=job["gateway"] or services!=set(job["services"].values())
            or s["manifest_sha256"]!=plan["sha256"] or read(run/"schedule.json")!=plan
            or s["window_start_s"]!=plan["warmup_s"] or s["window_duration_s"]!=plan["window_duration_s"]
            or s["planned"]!=plan["arrivals"]["window"] or s["workload"]!="development"):
        raise ValueError(f"wrong deployment, manifest or measurement window: {run}")
    return s


def check_idle(job,out,stage):
    log=out/f"{stage}-{time.time_ns()}.jsonl"
    if not observe(log,120):
        raise RuntimeError(f"no empty state at {stage}")
    receipt=load(log)[-1]
    state=receipt["state"]
    if state["policy"]!=job["policy"] or [r["name"] for r in state["replicas"]]!=list(job["services"]):
        raise ValueError(f"unexpected live routing policy or replica names at {stage}")
    return receipt


def plan_job(tag,gateway,services):
    policy,roles=LAYOUTS[tag]
    if (len(set(services))!=len(roles) or len(services)!=len(roles)
            or not all(re.fullmatch(r"[a-zA-Z0-9_-]+",value) for value in [gateway,*services])):
        raise ValueError("expected one run ID per replica in port order")
    if tag=="A1-reference" and (gateway!="G16-solo-native" or services!=["A1-ep8-clean-02"]):
        raise ValueError("A1 service identity changed")
    if roles==PP and any(not name.endswith("-"+role) for name,role in zip(services,roles)):
        raise ValueError("expected PP services in port order")
    return dict(tag=tag,gateway=gateway,policy=policy,services=dict(zip(roles,services)),**source())


def pressure_recheck(job,out,gate,services):
    # This extra diagnostic has its own receipt, never a replacement for a calibration window.
    request=RUNS/"ep-sequence-01/A1-recheck.json"
    if job["tag"]!="A1-reference" or not request.is_file():
        return
    intent=read(request)
    original=RUNS/"A1-reference-raw-k256-pressure-01"
    retry=RUNS/"A1-reference-raw-k256-pressure-02"
    folder=RUNS/"dev-pressure-v1/k256"
    schedule=read(folder/"schedule.json")
    if (intent["original"]!=original.name or intent["diagnostic"]!=retry.name
            or intent["sha256"]!=schedule["sha256"] or schedule["offered_rate"]!=10
            or intent["timeout_s"]!=read(original/"replay/client-meta.json")["timeout_s"]
            or read(original/"schedule.json")!=schedule or not (original/"wsl-tunnel-failure.log").exists()):
        raise ValueError("pressure recheck requires the recorded interrupted 10 RPS arrival plan")
    if not retry.exists():
        check_idle(job,out,"before-recheck")
        subprocess.run([sys.executable,"client/window_round.py",folder,retry,"--workload","development",
                        "--timeout",str(intent["timeout_s"])],check=True)
    for run in (original,retry):
        if not (run/"clock-after.json").is_file():
            raise RuntimeError(f"partial timing retained for inspection: {run}")
        subprocess.run([sys.executable,"eval/resume_window.py",folder,run,gate,*services.values()],check=True)
        check_record(run,job,schedule)
    save(retry/"reconnect.json",intent)
    subprocess.run([sys.executable,"eval/recheck_pair.py",retry],check=True)


def run_job(job):
    out=RUNS/f'{job["tag"]}-relative-01'
    out.mkdir(exist_ok=True)
    identity=out/"job.json"
    if identity.is_file() and read(identity)!=job:
        raise ValueError(f"existing job configuration differs at {identity}")
    if not identity.is_file():
        save(identity,job)
    completed=(out/"drained.json").exists()
    gate=RUNS/job["gateway"]/"routes.jsonl"
    services={role:RUNS/run for role,run in job["services"].items()}
    summary=[]
    for factor in job["factors"]:
        rate=Decimal(job["lambda0"])*Decimal(factor)
        folder,plan=schedule(rate)
        name=f'{job["tag"]}-clean-capacity-r{stamp(rate)}'
        for attempt in (1,2):
            run=RUNS/f"{name}-{attempt:02d}"
            engine=run/"engine"
            marker=out/(run.name+".json")
            if not marker.exists():
                if completed:
                    raise ValueError(f"missing membership record for completed sweep: {run}")
                save(marker,dict(reused=(engine/"score.json").exists(),run_id=run.name,plan_sha256=plan["sha256"]))
            history=read(marker)
            if history["plan_sha256"]!=plan["sha256"] or history["run_id"]!=run.name:
                raise ValueError(f"arrival plan changed: {run}")
            if not (engine/"score.json").exists():
                if completed or history["reused"]:
                    raise ValueError(f"missing archived score {run}")
                if not run.exists():
                    check_idle(job,out,"before-"+stamp(rate))
                    subprocess.run([sys.executable,"client/window_round.py",folder,run,"--workload","development"],check=True)
                if not (run/"clock-after.json").is_file():
                    raise RuntimeError(f"partial run retained for clock and terminal recovery: {run}")
                subprocess.run([sys.executable,"eval/resume_window.py",folder,run,gate,*services.values()],check=True)
            score=check_record(run,job,plan)
            status=verdict(score)
            if not (engine/"gateway-delivery.json").is_file():
                save(engine/"gateway-delivery.json",delivery(run/"replay",engine,gate))
            if len(services)>1 and not (engine/"replica-ownership.json").is_file():
                window=dict(run=run,quality=False,tokens={},planned=sum(plan["arrivals"].values()),
                    first=read(run/"clock-before.json")["probes"][-1]["server_us"],
                    last=read(run/"clock-after.json")["probes"][-1]["server_us"],
                    routes={r["request_id"]:r["replica"] for r in load(engine/"routes.jsonl")})
                ownership([window],services,job["policy"]=="static")
            row=dict(tag=job["tag"],lambda0=job["lambda0"],factor=factor,offered_rps=plan["offered_rate"],
                     run_id=run.name,reused=history["reused"],status=status,warmup_s=plan["warmup_s"],
                     window_duration_s=plan["window_duration_s"],engine_window_lower_s=score["server_window_duration_bounds_s"][0],
                     certified_queue_stable=score["queue_edge_bounds"]["certified_stable"],
                     **{k:score.get(k) for k in ("planned","success","passes","pass_ratio","goodput_rps","output_tokens_s",
                       "p95_ttft_us","p95_of_request_chunk_p95_us","p95_of_request_itl_p95_us","send_valid",
                       "matched_engine","drain_confirmed","manifest_sha256")},source=str(engine/"score.json"))
            summary.append(row)
            temp=out/"summary.tmp"
            with temp.open("w",encoding="utf-8-sig",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=summary[0])
                writer.writeheader()
                writer.writerows(summary)
            temp.replace(out/"summary.csv")
            print(json.dumps(row),flush=True)
            if status!="invalid":
                break
            if not score["drain_confirmed"] or not score["matched_engine"] or attempt==2:
                raise RuntimeError(f"invalid or incomplete deployment evidence, keep original: {run}")
    if not completed:
        pressure_recheck(job,out,gate,services)
        save(out/"drained.json",check_idle(job,out,"final"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag",choices=LAYOUTS)
    p.add_argument("gateway")
    p.add_argument("services",nargs="+")
    p.add_argument("--inherit-lock",type=int)
    args=p.parse_args()
    if Path.cwd()!=ROOT:
        raise ValueError("run from the project root in local WSL")
    path=RUNS/".client-queue.lock"
    if args.inherit_lock is not None:
        if not path.samefile(Path(f"/proc/self/fd/{args.inherit_lock}")):
            raise ValueError("wrong inherited traffic lock")
        fcntl.flock(args.inherit_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run_job(plan_job(args.tag,args.gateway,args.services))
    else:
        with path.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            run_job(plan_job(args.tag,args.gateway,args.services))


if __name__=="__main__":
    main()
