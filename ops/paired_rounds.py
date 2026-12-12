"""Run the interleaved WSL replays, simple controls and registered challenges."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from layout import GROUPS, ROOT, launch, stop
from evidence_io import append_attempt, publish


ORDER = [["A1","A2","B"],["A2","B","A1"],["B","A1","A2"]]


def command(argv, out):
    with out.open("x") as log:
        print(json.dumps(list(map(str,argv))),file=log,flush=True)
        subprocess.run(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)


def until_free():
    from layout import remote
    for _ in range(80):
        values=remote("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", retry_safe=True)
        if len(values.splitlines()) == 8 and all(int(v)<300 for v in values.splitlines()):
            return
        time.sleep(2)
    raise RuntimeError("previous service has not released all GPU allocations")


def verify_sources(contract):
    for name, expected in contract["local_sources_sha256"].items():
        source = (ROOT / name).resolve(strict=True)
        if not source.is_relative_to(ROOT) or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"frozen measurement source changed: {name}")
    if not contract["local_sources_sha256"]:
        raise ValueError("missing measurement source digests")
    verify_tunnel(contract)


def verify_tunnel(contract):
    if "wsl_transport" in contract:
        from transport_mode import check_tunnel
        deadline = time.monotonic() + 90
        while True:
            try:
                return check_tunnel(contract["wsl_transport"]["mode"])
            except (OSError, RuntimeError, subprocess.SubprocessError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(2)


def diagnose(run):
    assembled = run/"assembled"
    if not (assembled/"score.json").exists():
        return
    jobs = {"kv-baseline": [ROOT/"eval/kv_baseline.py", assembled],
            "transport-audit": [ROOT/"eval/transport_audit.py", run/"measure/replay", assembled]}
    assembly = assembled/"assemble-command.json"
    if assembly.is_file():
        argv = json.loads(assembly.read_bytes())
        gateway = argv[argv.index("--gateway-log") + 1]
        jobs["gateway-delivery"] = [ROOT/"eval/gateway_delivery.py", run/"measure/replay", assembled, gateway]
    for name, argv in jobs.items():
        dest = assembled/(name+".json")
        if not dest.exists():
            temp = dest.with_suffix(".tmp")
            with temp.open("w") as out:
                subprocess.run([sys.executable, *argv], cwd=ROOT, stdout=out, check=True)
            json.loads(temp.read_bytes())
            temp.replace(dest)


def snapshot_tunnel(run, stage):
    record = {"wall_ns": time.time_ns()}
    try:
        fields = subprocess.check_output([
            "systemctl", "--user", "show", "moe-h24-stream-20261211.service",
            "--property=NRestarts,MainPID,InvocationID,ActiveEnterTimestamp,ActiveState"],
            text=True, timeout=5, stderr=subprocess.STDOUT)
        record.update(line.split("=", 1) for line in fields.splitlines() if "=" in line)
        record["boot_id"] = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        if (ROOT/"runs/WSL-model-transport-01/choice.json").exists():
            from transport_mode import negotiated
            record["compression"] = negotiated(record["InvocationID"])
    except (OSError, subprocess.SubprocessError) as exc:
        record["error"] = str(exc)
    (run/f"tunnel-{stage}.json").write_text(json.dumps(record, indent=2)+"\n")


def replay(run, manifest, start_s, duration_s, timeout_s):
    snapshot_tunnel(run, "before")
    try:
        command([sys.executable,ROOT/"client/formal.py",manifest,run/"measure",
                 "--timeout",str(timeout_s),"--window-start-s",str(start_s),
                 "--window-duration-s",str(duration_s)],run/"formal.log")
    finally:
        snapshot_tunnel(run, "after")


def assemble(run, cfg, manifest, start_s, duration_s, lag_limit_ms):
    target = run/"assembled"
    if (target/"score.json").exists():
        score = json.loads((target/"score.json").read_bytes())
        if (score["manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest()
                or score["window_start_s"] != start_s or score["window_duration_s"] != duration_s
                or score["lag_limit_ms"] != lag_limit_ms or score["client_run_id"] != run.name):
            raise ValueError("saved score does not belong to the frozen replay")
        return score
    if target.exists():
        if target.is_symlink() or not target.is_dir():
            raise ValueError(f"unexpected assembly path {target}")
        target.rename(run/f"assembled-incomplete-{time.time_ns()}")
    tag = cfg["run_id"]
    engines=[ROOT/"runs"/(tag+"-"+g) for g in GROUPS[cfg["layout"]]]
    tokens=[p for d in engines for p in sorted(d.glob("tokens-*.jsonl"))]
    steps=[p for d in engines for p in sorted(d.glob("steps-*.jsonl"))]
    if not tokens or not steps:
        raise RuntimeError("missing recovered native token or logical step files")
    measure=run/"measure"
    log = run/"assemble.log"
    if log.exists():
        log = run/f"assemble-{time.time_ns()}.log"
    with TemporaryDirectory(dir=run) as tmp:
        output = Path(tmp)/"assembled"
        command([sys.executable,ROOT/"eval/assemble.py",manifest,measure/"replay",
                 "--clock",measure/"clock-before.json","--clock-after",measure/"clock-after.json",
                 "--gateway-log",ROOT/"runs"/(tag+"-gateway")/"routes.jsonl",
                 "--tokens",*tokens,"--steps",*steps,"--start-s",str(start_s),
                 "--duration-s",str(duration_s),"--lag-limit-ms",str(lag_limit_ms),
                 "--out",output],log)
        score = json.loads((output/"score.json").read_bytes())
        output.rename(target)
    return score


def recover_service(run):
    if not (run/"stopped").exists():
        stop(run)
        (run/"stopped").touch()


def run_one(contract, label, idx, tag, manifest, digest):
    variants={**contract["variants"],**contract.get("simple_controls",{})}
    cfg=dict(variants[label],run_id=tag,contract_sha256=digest)
    run=ROOT/"runs"/tag
    if run.exists():
        if json.loads((run/"layout.json").read_bytes()) != cfg:
            raise ValueError(f"layout changed for {tag}")
        recover_service(run)
        if not (run/"measure/clock-after.json").exists():
            raise RuntimeError(f"interrupted window {tag}, service stopped and partial evidence retained")
    else:
        until_free()
        try:
            launch(cfg,run)
            verify_tunnel(contract)
            replay(run, manifest, contract["start_s"], contract["duration_s"], contract["timeout_s"])
        finally:
            if (run/"layout.json").exists():
                recover_service(run)
    result=assemble(run, cfg, manifest, contract["start_s"], contract["duration_s"], contract["lag_limit_ms"])
    return dict(label=label,round=idx,run_id=tag,send_valid=result["send_valid"],
                matched_engine=result["matched_engine"],goodput=result["goodput_rps"],
                drain_confirmed=result.get("drain_confirmed", False),
                accepted_levels=result["accepted_levels"])


def check_saved(contract, digest, entry, manifest):
    """Recheck the first valid attempt against the same closed measurement."""
    tag = entry["run_id"]
    directory = ROOT/"runs"/tag
    if not (directory/"measure/clock-after.json").is_file() or not (directory/"stopped").exists():
        raise ValueError(f"journal points to an unclosed or missing run: {tag}")
    saved = run_one(contract,entry["label"],entry["round"],tag,manifest,digest)
    if any(entry.get(key) != value for key, value in saved.items()):
        raise ValueError(f"journal conflicts with the reconstructed result: {tag}")
    diagnose(directory)


def execute(a):
    import fcntl
    raw=a.contract.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    contract=json.loads(raw)
    if digest!=a.sha256 or contract["duration_s"]<600:
        raise ValueError("contract digest mismatch or window shorter than 600 seconds")
    if set(contract["variants"])!={"A1","A2","B"} or len(contract["manifests"])!=3:
        raise ValueError("expected A1/A2/B and three paired manifests")
    controls=contract.get("simple_controls",{})
    if not set(controls)<=set(("A3","A4","A5","B4","S1")):
        raise ValueError("unknown additional simple control")
    if a.phase == "challenge":
        items = contract["challenge_manifests"]
        repeats = contract.get("high_load_repeats", {"rates": [5, 10], "order": [["A2", "B"], ["B", "A2"]]})
        schedule = repeats["order"]
        additional = contract.get("extra_high_control")
        added = [i for i,x in enumerate(items) if additional and x["offered_rps"] == additional["rate"]]
        if additional and (len(added) != 3 or additional["label"] != "B4" or
                           additional["positions"] != ["before","after","after"]):
            raise ValueError("unexpected number or order of B4 challenge windows")
        def valid_order(idx, order):
            if idx in added:
                position = 0 if additional["positions"][added.index(idx)] == "before" else -1
                return ("B4" in controls and sorted(order)==["A2","B","B4"] and order[position]=="B4")
            return sorted(order) == ["A2","B"]
        if ([item["offered_rps"] for item in items] != repeats["rates"] or len(schedule) != len(items)
                or any(not valid_order(i, order) for i,order in enumerate(schedule))
                or any(len({item["sha256"] for item in items if item["offered_rps"] == rate}) != 1
                       for rate in set(repeats["rates"]))):
            raise ValueError("challenge schedule or repeated high-load manifest differs from the registration")
        prefix = "challenge"
    else:
        items = contract["manifests"]
        schedule = [[*round_order,*controls] for round_order in ORDER]
        prefix = "formal"
    manifests=[]
    for item in items:
        path=ROOT/item["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item["sha256"]:
            raise ValueError(f"manifest identity changed: {path}")
        manifests.append(path)
    batch=ROOT/"runs"/(("challenge-" if a.phase == "challenge" else "paired-")+digest[:12])
    batch.mkdir(exist_ok=True)
    publish(batch/"contract.json", raw)
    with (batch/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        journal=batch/"results.jsonl"
        entries=[json.loads(x) for x in journal.read_text().splitlines()] if journal.exists() else []
        for entry in entries:
            idx = entry["round"]
            if (entry.get("contract_sha256") != digest or not 1 <= idx <= len(items)
                    or entry["manifest_sha256"] != items[idx-1]["sha256"] or entry["phase"] != a.phase
                    or entry["label"] not in schedule[idx-1]):
                raise ValueError("saved attempt does not belong to the sealed evaluation")
        for i,order in enumerate(schedule,1):
            for label in order:
                prev=[r for r in entries if r["round"]==i and r["label"]==label]
                for attempt, entry in enumerate(prev, 1):
                    if entry["run_id"] != f"{prefix}-{digest[:8]}-r{i}-{label}-t{attempt}":
                        raise ValueError("unexpected run ID or trial sequence in the attempt journal")
                complete = [r for r in prev if r.get("send_valid") and r.get("matched_engine")]
                if complete:
                    if len(complete) != 1 or complete[0] is not prev[-1]:
                        raise ValueError(f"extra measurement after first valid trial for round {i}, {label}")
                    check_saved(contract,digest,complete[0],manifests[i-1])
                    continue
                # Give a resumed queue fresh attempt IDs after diagnosis. Keep
                # every invalid/error record and never repeat a valid result.
                for attempt in range(len(prev)+1,len(prev)+3):
                    verify_sources(contract)
                    tag=f"{prefix}-{digest[:8]}-r{i}-{label}-t{attempt}"
                    try:
                        row=run_one(contract,label,i,tag,manifests[i-1],digest)
                    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as e:
                        # A closed window may still need log collection or assembly.
                        # Recover it under the same ID before committing a journal row.
                        run = ROOT/"runs"/tag
                        if (run/"measure/clock-after.json").is_file() or (run.exists() and
                                (not (run/"stopped").exists() or isinstance(e, ValueError))):
                            with (run/"recovery-errors.jsonl").open("a") as log:
                                print(json.dumps(dict(wall_ns=time.time_ns(),error=str(e))),file=log)
                            raise
                        row=dict(label=label,round=i,run_id=tag,error=str(e))
                    row["phase"] = a.phase
                    row["contract_sha256"] = digest
                    row["manifest_sha256"] = items[i-1]["sha256"]
                    if "offered_rps" in items[i-1]:
                        row["offered_rps"] = items[i-1]["offered_rps"]
                    append_attempt(journal, row)
                    entries.append(row)
                    print(json.dumps(row),flush=True)
                    diagnose(ROOT/"runs"/tag)
                    if row.get("send_valid") and row.get("matched_engine"):
                        break
                    if row.get("error"):
                        raise RuntimeError(f"{tag}: {row['error']}; retained for diagnosis")
        valid={(r["round"],r["label"]) for r in entries if r.get("send_valid") and r.get("matched_engine")}
        missing=[(i,label) for i,order in enumerate(schedule,1) for label in order if (i,label) not in valid]
        (batch/"completion.json").write_text(json.dumps(dict(valid=len(valid),missing=missing),indent=2)+"\n")
        if missing:
            raise RuntimeError(f"formal comparison incomplete; invalid or missing measurements: {missing}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("contract",type=Path)
    p.add_argument("--sha256",required=True)
    p.add_argument("--phase", choices=("primary","challenge"), default="primary")
    execute(p.parse_args())
