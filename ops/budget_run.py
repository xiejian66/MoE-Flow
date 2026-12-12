"""Use the original sealed measurements in an explicitly time-limited server window."""
import fcntl
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from evidence_io import append_attempt, publish
from layout import ROOT
from paired_rounds import ORDER, check_saved, diagnose, run_one, verify_sources
from prepare_frozen import prepare
from transport_mode import activate, decision

RUNS = ROOT/"runs"


def read(path):
    return json.loads(path.read_bytes())


def replace(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2)+"\n")
    tmp.replace(path)


def call(script, *args):
    print(datetime.now().isoformat(), script, *map(str, args), flush=True)
    subprocess.run([sys.executable, "-B", "-u", script, *args], check=True, cwd=ROOT)


def slots(contract, phase):
    budget = contract["server_budget"]
    if phase == "primary":
        if budget["primary_order"] != ORDER or len(contract["manifests"]) != 3:
            raise ValueError("unexpected primary comparison")
        return [(i, name, contract["manifests"][i-1]) for i, row in enumerate(ORDER, 1) for name in row]
    item = contract["challenge_manifests"][5]
    order = contract["high_load_repeats"]["order"][5]
    if item["offered_rps"] != 7.5 or order[:2] != ["B", "A2"]:
        raise ValueError("expected the registered B then A2 challenge at 7.5/s")
    return [(6, name, item) for name in order[:2]]


def valid(row):
    return row.get("send_valid") and row.get("matched_engine") and not row.get("error")


def timed(contract, path, digest, phase, until, reserve):
    prefix, dirname = ("formal", "paired") if phase == "primary" else ("challenge", "challenge")
    batch = RUNS/f"{dirname}-{digest[:12]}"
    batch.mkdir(exist_ok=True)
    publish(batch/"contract.json", path.read_bytes())
    journal = batch/"results.jsonl"
    plan = slots(contract, phase)
    expected = {(i, label): item for i,label,item in plan}
    entries = [json.loads(line) for line in journal.read_bytes().splitlines()] if journal.exists() else []
    for entry in entries:
        item = expected[entry["round"],entry["label"]]
        if (entry["phase"] != phase or entry["contract_sha256"] != digest
                or entry["manifest_sha256"] != item["sha256"]):
            raise ValueError("journal does not match the contract")
    for i, label, item in plan:
        manifest = ROOT/item["path"]
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("manifest digest mismatch")
        prior = [row for row in entries if (row["round"], row["label"]) == (i, label)]
        base = f"{prefix}-{digest[:8]}-r{i}-{label}-t"
        if any(row["run_id"] != base+str(j) for j,row in enumerate(prior, 1)):
            raise ValueError("wrong attempt order")
        if any(valid(row) for row in prior):
            if not valid(prior[-1]) or any(valid(row) for row in prior[:-1]):
                raise ValueError("attempt after a valid result")
            check_saved(contract,digest,prior[-1],manifest)
            continue
        for attempt in range(len(prior)+1,3):
            tag = base+str(attempt)
            run = RUNS/tag
            if not run.exists() and until-time.time() < 930+reserve:
                print("Time reserved for QA or recovery before",tag,flush=True)
                return False
            verify_sources(contract)
            print(datetime.now().isoformat(),"begin",tag,flush=True)
            try:
                row = run_one(contract,label,i,tag,manifest,digest)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                if (run/"measure/clock-after.json").is_file() or (run.exists() and
                        (not (run/"stopped").exists() or isinstance(exc, ValueError))):
                    raise
                row = dict(label=label,round=i,run_id=tag,error=str(exc))
            row.update(phase=phase,contract_sha256=digest,manifest_sha256=item["sha256"],
                       offered_rps=item["offered_rps"])
            append_attempt(journal, row)
            entries.append(row)
            print(datetime.now().isoformat(),json.dumps(row),flush=True)
            diagnose(run)
            if valid(row):
                break
    good = {(row["round"],row["label"]) for row in entries if valid(row)}
    missing = [(i,label) for i,label,item in plan if (i,label) not in good]
    replace(batch/"budget-completion.json",dict(valid=len(good),missing=missing,
            scope="server-budget-1212", planned=len(plan)))
    return not missing


def supplementary(contract, path, digest, labels, until):
    out = RUNS/f"supplementary-{digest[:12]}"
    out.mkdir(exist_ok=True)
    result = out/"results.json"
    saved = read(result) if result.exists() else dict(contract_sha256=digest, layouts={})
    if saved["contract_sha256"] != digest:
        raise ValueError("another contract")
    layouts = saved["layouts"]
    for label in labels:
        if label in layouts:
            continue
        if until-time.time() < (590 if label == "A0" else 715):
            print("Insufficient time to open another quality service",label,flush=True)
            return False
        base = [] if label == "A0" else [
            "--quality-base",RUNS/layouts["A0" if label=="A1" else "A1"]["quality"]]
        call("ops/heldout_service.py",path,"--sha256",digest,"--label",label,"--attempt","1",*base)
        tag = f"heldout-{digest[:8]}-{label}-t1"
        q = RUNS/f"{tag}-quality"
        quality = read(q/"full-summary.json")
        selected, attempts = {}, []
        if label != "A0":
            for name in contract["server_budget"]["service_profiles"]:
                rid = f"{tag}-{name}"
                s = read(RUNS/rid/"assembled/score.json")
                ok = bool(s["send_valid"] and s["matched_engine"])
                attempts.append(dict(run_id=rid,valid=ok,planned=s["planned"],
                                     passes=s["passes"],drain_confirmed=s["drain_confirmed"]))
                if ok:
                    selected[name] = rid
        missing = [] if label=="A0" else [n for n in contract["supplementary_workload_protocol"]["order"]
                                         if n not in selected]
        layouts[label] = dict(selected=selected,attempts=attempts,missing=missing,quality=q.name,
                              complete=quality["complete_observations"],
                              all_200_observed=quality["all_200_observed"])
        replace(result,saved)
        print(datetime.now().isoformat(),label,quality["complete_observations"],flush=True)
    return True


def main():
    if Path.cwd() != ROOT or (RUNS/".timing-active").exists():
        raise RuntimeError("wrong working directory or another measurement active")
    frozen = RUNS/"frozen-01"
    if not (frozen/"selection.json").exists() and not (RUNS/"WSL-model-transport-01/choice.json").exists():
        activate(decision())
    with (RUNS/".dev-layouts.lock").open("a") as dev, (RUNS/".client-queue.lock").open("a") as queue:
        for lock in (dev,queue):
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (RUNS/".timing-active").exists():
            raise RuntimeError("another measurement active")
        path,digest = prepare(frozen)
        print("SEALED",digest,flush=True)
        contract = read(path)
        verify_sources(contract)
        call("client/archive_inputs.py","--contract",path)
        b = contract["server_budget"]
        until = datetime.fromisoformat(b["collect_by"]).timestamp()
        if (contract["duration_s"],contract["primary_rps"],contract["start_s"]) != (620,2.5,40):
            raise ValueError("unregistered timing")
        # Reserve ~33 min of server access for full A0/A1/B quality before admitting a new primary trial.
        core = timed(contract,path,digest,"primary",until,1980)
        qa = supplementary(contract,path,digest,b["quality_order"],until)
        if not core and qa:
            core = timed(contract,path,digest,"primary",until,0)
        high = timed(contract,path,digest,"challenge",until,0) if qa and core else False
        if qa and time.time() < until-715:
            supplementary(contract,path,digest,["A2"],until)
        replace(frozen/"server-budget-summary.json",dict(contract_sha256=digest,
                primary_complete=core,quality_suites_recorded=qa,challenge_pair_complete=high,
                closed_at=datetime.now().astimezone().isoformat()))


if __name__ == "__main__":
    main()
