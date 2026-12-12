"""Bind and replay the frozen low load, Azure mixed traffic and long-prompt burst."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from layout import ROOT, launch, stop
from paired_rounds import assemble, command, diagnose, replay, until_free, verify_sources, verify_tunnel
from evidence_io import publish


PROTOCOL = dict(low_rps=1, low_warmup_s=40, low_duration_s=200, decode_input=128, decode_output=256,
                azure_window="holdout", azure_mean_rps=2.5, mixed_requests=96, burst_requests=32,
                input_cap=4096, output_cap=256, order=["low", "mixed", "burst"])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind_workloads(directory, selection_sha):
    directory = directory.resolve()
    p = PROTOCOL
    if not directory.exists():
        with TemporaryDirectory(dir=directory.parent) as tmp:
            work = Path(tmp)/"profiles"
            work.mkdir()
            azure = work/"azure-arrivals.jsonl"
            def build(script, *args):
                subprocess.run([sys.executable, ROOT/script, *map(str,args)], check=True)
            build("moe-ep-topology-study/high-concurrency/build_arrivals.py",
                  "--csv",ROOT/"data/AzureLLMInferenceTrace_conv.csv","--window",p["azure_window"],
                  "--rate",p["azure_mean_rps"],"--out",azure)
            items = {}
            for name in p["order"]:
                dest = work/(name+".jsonl")
                opts = ["--input-cap",p["input_cap"],"--output-cap",p["output_cap"]]
                start = 0
                if name == "low":
                    start = p["low_warmup_s"]
                    duration = p["low_duration_s"]
                    opts = ["--mode","decode","--rps",p["low_rps"],"--limit",(start+duration)*p["low_rps"],
                            "--input-cap",p["decode_input"],"--output-cap",p["decode_output"]]
                elif name == "mixed":
                    opts += ["--mode","mixed","--arrivals",azure,"--limit",p["mixed_requests"]]
                else:
                    opts += ["--mode","burst","--limit",p["burst_requests"]]
                build("client/manifest.py","--split","holdout",*opts,"--out",dest)
                arrivals = [json.loads(line)["arrival_offset_us"] for line in dest.read_bytes().splitlines()]
                if name != "low":
                    if len(arrivals) != p[name+"_requests"]:
                        raise ValueError(f"incomplete frozen {name} manifest")
                    duration = max(arrivals)/1e6+0.5
                items[name] = dict(path=(directory/dest.name).relative_to(ROOT).as_posix(), sha256=digest(dest),
                                   start_s=start,duration_s=duration,arrivals=len(arrivals))
            (work/"profiles.json").write_text(json.dumps(dict(selection_sha256=selection_sha,
                       protocol=p, workloads=items),indent=2)+"\n")
            work.rename(directory)
    saved = json.loads((directory/"profiles.json").read_bytes())
    if saved["selection_sha256"] != selection_sha or saved["protocol"] != p:
        raise ValueError("held-out supplementary inputs belong to a different selection")
    verify_inputs(saved["workloads"])
    return saved["workloads"]


def verify_inputs(items):
    if set(items) != set(PROTOCOL["order"]):
        raise ValueError("incomplete supplementary workload set")
    for item in items.values():
        path = (ROOT/item["path"]).resolve(strict=True)
        if not path.is_relative_to(ROOT) or digest(path) != item["sha256"]:
            raise ValueError(f"supplementary input changed: {path}")


def measure_quality(a, contract, directory, output):
    import fcntl
    qa = contract["quality_protocol"]
    inputs = a.contract.resolve().parent/"quality-inputs"
    argv = [sys.executable, ROOT/"eval/full_quality.py", "--contract", a.contract.resolve(),
            "--inputs", inputs, "--out", output, "--input-cap", str(qa["input_cap"]),
            "--output-cap", str(qa["output_cap"]), "--timeout", str(qa["timeout"]),
            "--rps", str(qa["rps"]), "--quality-retries", str(qa["quality_retries"])]
    if a.quality_base:
        argv.extend(["--base", a.quality_base.resolve()])
    # Keep background remote-log copies off the client link during quality measurements too.
    with (ROOT/"runs/.network-io.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        gate = ROOT/"runs/.timing-active"
        gate.write_text(str(output.resolve())+"\n")
        try:
            log = directory/"quality.log"
            if log.exists():
                log = directory/f"quality-resume-{time.time_ns()}.log"
            command(argv, log)
        finally:
            gate.unlink(missing_ok=True)


def next_deployment(root, cfg):
    """Use a fresh physical ID after an interruption, keeping the original logical trial."""
    directory = root
    number = 0
    while directory.exists():
        if json.loads((directory/"layout.json").read_bytes()) != dict(cfg, run_id=directory.name):
            raise ValueError(f"wrong layout for interrupted deployment {directory.name}")
        if not (directory/"stopped").exists():
            stop(directory)
            (directory/"stopped").touch()
        number += 1
        directory = root.with_name(f"{root.name}-restart{number}")
    return directory


def run(a):
    raw = a.contract.read_bytes()
    if hashlib.sha256(raw).hexdigest() != a.sha256:
        raise ValueError("contract SHA-256 mismatch")
    contract = json.loads(raw)
    variants = {"A0": contract["quality_reference"], **contract["variants"], **contract["simple_controls"]}
    reference = a.label == "A0"
    if reference and a.quality_base:
        raise ValueError("the original BF16 quality reference has no quality parent")
    if a.quality_base:
        parent = json.loads((a.quality_base/"full-summary.json").read_bytes())
        if parent["config"]["contract_sha256"] != a.sha256:
            raise ValueError("the quality parent belongs to another contract")
    verify_sources(contract)
    items = contract["supplementary_manifests"]
    verify_inputs(items)
    tag = f"heldout-{a.sha256[:8]}-{a.label}-t{a.attempt}"
    cfg = dict(variants[a.label], run_id=tag, contract_sha256=a.sha256)
    root = ROOT/"runs"/tag
    def folder_for(name):
        return root.with_name(tag+"-"+name)
    profiles = [] if reference else contract.get("server_budget", {}).get("service_profiles", PROTOCOL["order"])
    if profiles and profiles != [n for n in PROTOCOL["order"] if n in profiles]:
        raise ValueError("unknown supplementary schedule")
    def closed(name):
        return (folder_for(name)/"measure/clock-after.json").is_file()
    if root.exists():
        if json.loads((root/"layout.json").read_bytes()) != cfg:
            raise ValueError("existing service configuration differs from this contract")
        # launch() records layout.json before dispatch. A failed first start may
        # have no contract copy yet, but it must not have produced measurements.
        for file, content in ((root/"contract.json",raw), (root/"contract.sha256",(a.sha256+"\n").encode())):
            if not file.exists() and not any(folder_for(n).exists() for n in (*profiles,"quality")):
                publish(file, content)
            if file.read_bytes() != content:
                raise ValueError(f"saved contract differs for {tag}")
    elif a.assemble_only:
        raise FileNotFoundError(root)
    elif any(folder_for(name).exists() for name in (*PROTOCOL["order"], "quality")):
        raise FileExistsError(f"orphaned measurements for {tag}")
    if not a.assemble_only and not (root/"recovered").exists():
        service = next_deployment(root, cfg)
        need_quality = (reference or a.quality_base) and not (folder_for("quality")/"full-summary.json").exists()
        if need_quality or not all(closed(n) for n in profiles):
            until_free()
            try:
                launch(dict(cfg,run_id=service.name),service)
                publish(service/"contract.sha256", (a.sha256+"\n").encode())
                publish(service/"contract.json", raw)
                for name in profiles:
                    item = items[name]
                    verify_tunnel(contract)
                    folder = folder_for(name)
                    if closed(name):
                        # Restore the same warmup history. Never score the extra replay.
                        folder = service/("warmup-"+name)
                    elif folder.exists():
                        partial = service/("interrupted-"+name)
                        if folder.resolve().parent != root.parent or partial.resolve().parent != service:
                            raise ValueError("unexpected interrupted measurement directory")
                        folder.rename(partial)
                    folder.mkdir()
                    (folder/"deployment.txt").write_text(service.name+"\n")
                    replay(folder, ROOT/item["path"], item["start_s"], item["duration_s"], contract["timeout_s"])
                if need_quality:
                    verify_tunnel(contract)
                    measure_quality(a, contract, service, folder_for("quality"))
            finally:
                if (service/"layout.json").exists():
                    stop(service)
                    (service/"stopped").touch()
        (root/"recovered").touch()
    if reference or (a.quality_base and not a.assemble_only):
        quality = folder_for("quality")
        if not (quality/"full-summary.json").is_file():
            raise RuntimeError(f"missing quality results for closed service {tag}")
        summary = json.loads((quality/"full-summary.json").read_bytes())
        identity = json.loads((quality/"quality-run.json").read_bytes())
        parent = str(a.quality_base.resolve()) if a.quality_base else None
        if (summary["config"]["contract_sha256"] != a.sha256 or identity["config"] != summary["config"]
                or identity["base"] != parent or summary["unique_questions"] != 200):
            raise ValueError(f"quality parent or measurement identity changed for {tag}")
    if reference:
        print(json.dumps({"label": "A0", "questions": summary["unique_questions"],
                          "complete": summary["complete_observations"]}), flush=True)
        return
    for name in profiles:
        item = items[name]
        folder = folder_for(name)
        if a.assemble_only and not (folder/"measure/clock-after.json").exists():
            print(f"{folder.name}: missing post-run clock observations",file=sys.stderr)
            continue
        receipt = folder/"deployment.txt"
        service_id = receipt.read_text().strip() if receipt.is_file() else tag
        prefix = tag+"-restart"
        if service_id != tag and not (service_id.startswith(prefix) and service_id[len(prefix):].isdigit()):
            raise ValueError(f"invalid deployment ID for {folder.name}")
        deployed = dict(cfg,run_id=service_id)
        if json.loads((ROOT/"runs"/service_id/"layout.json").read_bytes()) != deployed:
            raise ValueError(f"deployment configuration differs for {folder.name}")
        score = assemble(folder, deployed, ROOT/item["path"], item["start_s"], item["duration_s"], contract["lag_limit_ms"])
        diagnose(folder)
        if name == "burst" and score["route_count"] and not (folder/"assembled/burst-recovery.json").exists():
            log = folder/"burst.log"
            if log.exists():
                log = folder/f"burst-resume-{time.time_ns()}.log"
            command([sys.executable,ROOT/"analysis/burst_recovery.py",folder/"assembled",
                     ROOT/"runs"/(service_id+"-gateway")/"routes.jsonl",folder/"measure/replay/client.jsonl",
                     "--out",folder/"assembled/burst-recovery.json"],log)
        print(json.dumps(dict(label=a.label,workload=name,planned=score["planned"],passes=score["passes"],
                              send_valid=score["send_valid"],matched_engine=score["matched_engine"])),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("contract",type=Path)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--label",required=True)
    cli.add_argument("--attempt",type=int,default=1)
    cli.add_argument("--assemble-only",action="store_true",help="recover closed windows from an interrupted series")
    cli.add_argument("--quality-base",type=Path,help="evaluate all 200 QA items on the same warm service after timing")
    run(cli.parse_args())
