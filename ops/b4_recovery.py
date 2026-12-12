"""One separate, pre-registered B4 10/s recovery check after the original frozen experiment."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

from evidence_io import publish
from paired_rounds import ROOT, diagnose, run_one, verify_sources


PROTOCOL="runs/B4-protocol/transport-recheck.json"


def read(file):
    return json.loads(file.read_bytes())


def check_plan(contract,plan):
    if (plan["label"]!="B4" or plan["first_attempts"]!=1 or plan["extra_attempts"]!=1
            or plan["diagnostic_rate"]!=10 or plan["scheduled_high_rate"]!=7.5
            or contract["extra_high_control"]["rate"]!=7.5
            or contract["simple_controls"]["B4"]["layout"]!="B4"
            or (contract["start_s"],contract["duration_s"],contract["timeout_s"])!=(40,620,120)):
        raise ValueError("B4 plan disagrees with the sealed schedule")
    entries=[x for x in contract["challenge_manifests"] if x["offered_rps"]==10]
    if len(entries)!=3 or len({x["sha256"] for x in entries})!=1:
        raise ValueError("no unique 10/s challenge manifest")
    return entries[0]


def reason(result,before,after):
    if not result["send_valid"] or not result["matched_engine"]:
        return "invalid dispatch or record matching"
    fields=("MainPID","InvocationID","boot_id","NRestarts")
    if any(any(k not in side for k in fields) or side.get("ActiveState")!="active"
           or not side["InvocationID"] or str(side["MainPID"])=="0" for side in (before,after)):
        return "tunnel status missing"
    if any(before[k]!=after[k] for k in fields):
        return "tunnel restarted"
    return None


def check_complete(runs,digest,contract):
    for kind in ("paired","challenge"):
        receipt=read(runs/f"{kind}-{digest[:12]}"/"completion.json")
        if receipt["missing"] or receipt["valid"]<=0:
            raise RuntimeError("finish scheduled paired trials first")
    suite=read(runs/f"supplementary-{digest[:12]}"/"results.json")
    labels={"A0",*contract["variants"],*contract["simple_controls"]}
    if (suite["contract_sha256"]!=digest or set(suite["layouts"])!=labels
            or any(r["missing"] or not r["all_200_observed"] for r in suite["layouts"].values())):
        raise RuntimeError("finish supplementary trials and full quality checks first")


def execute(path,digest):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError("different frozen contract")
    c=json.loads(raw)
    runs=ROOT/"runs"
    check_complete(runs,digest,c)
    if not {PROTOCOL,"ops/b4_recovery.py"}<=c["local_sources_sha256"].keys():
        raise ValueError("missing pre-registered extension")
    item=check_plan(c,read(ROOT/PROTOCOL))
    manifest=ROOT/item["path"]
    if hashlib.sha256(manifest.read_bytes()).hexdigest()!=item["sha256"]:
        raise ValueError("wrong challenge input")
    directory=runs/f"transport-recheck-{digest[:12]}"
    publish(directory/"sealed-reference.json",json.dumps(dict(
        contract_sha256=digest,manifest_sha256=item["sha256"],
        registration_sha256=c["local_sources_sha256"][PROTOCOL]),indent=2).encode())
    results=[]
    for attempt in (1,2):
        verify_sources(c)
        rid=f"B4-recheck-{digest[:8]}-t{attempt}"
        run=runs/rid
        try:
            row=run_one(c,"B4",1,rid,manifest,digest)
        except (RuntimeError,subprocess.SubprocessError,OSError) as exc:
            if (run/"measure/clock-after.json").is_file() or not (run/"stopped").is_file():
                raise  # recover the same deployment or reassemble this same closed trial
            row=dict(run_id=rid,interrupted=True,reason="deployment or measurement interrupted")
            publish(directory/f"t{attempt}-interruption.txt",b"interrupted before closure, service stopped\n")
            print(rid,type(exc).__name__,flush=True)
        else:
            diagnose(run)
            before,after=[read(run/f"tunnel-{x}.json") if (run/f"tunnel-{x}.json").is_file() else {}
                          for x in ("before","after")]
            s=read(run/"assembled/score.json")
            row.update(interrupted=False,reason=reason(row,before,after),
                       planned=s["planned"],success=s["success"],passes=s["passes"],
                       coverage64=s["progress"]["fraction_at_or_above"]["64"],
                       lower64=s.get("guaranteed_coverage_lower_bound",{}).get("64"))
        row.update(attempt=attempt,scope="diagnostic_only",contract_sha256=digest,
                   manifest_sha256=item["sha256"])
        publish(directory/f"t{attempt}.json",(json.dumps(row,indent=2,sort_keys=True)+"\n").encode())
        print(json.dumps(row),flush=True)
        results.append(row)
        if not row["reason"]:
            break
    publish(directory/"attempts.json",(json.dumps(results,indent=2,sort_keys=True)+"\n").encode())


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("contract",type=Path)
    args.add_argument("--sha256",required=True)
    a=args.parse_args()
    with (ROOT/"runs/.client-queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (ROOT/"runs/.timing-active").is_file():
            raise RuntimeError("measurement active")
        execute(a.contract.resolve(),a.sha256)
