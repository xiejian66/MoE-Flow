"""Drive one sealed experiment from WSL. Resume using the original contract and SHA."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from heldout_service import PROTOCOL
from layout import ROOT
from paired_rounds import verify_sources


def call(script, *args):
    argv = [sys.executable, script, *map(str, args)]
    print(json.dumps(argv, ensure_ascii=False), flush=True)
    subprocess.run(argv, cwd=ROOT, check=True)


def read(path):
    return json.loads(path.read_bytes())


def run(contract_path, digest):
    raw = contract_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("bound contract SHA-256 mismatch")
    contract = json.loads(raw)
    verify_sources(contract)
    args = [contract_path, "--sha256", digest]
    runs = ROOT/"runs"
    for phase, folder in (("primary", "paired"), ("challenge", "challenge")):
        call("ops/paired_rounds.py", *args, "--phase", phase)
        call("analysis/paired_results.py", runs/f"{folder}-{digest[:12]}")

    # Keep the first valid timing per workload. Only dispatch or record alignment
    # failures justify repeating a suite. SLO misses, timeouts and low F1 stand.
    out = runs/f"supplementary-{digest[:12]}"
    out.mkdir(exist_ok=True)
    bases = {}
    results = {}
    for label in ("A0", "A1", "A2", "B", *contract["simple_controls"]):
        prefix = f"heldout-{digest[:8]}-{label}"
        base = [] if label == "A0" else ["--quality-base", bases["A0" if label == "A1" else "A1"]]
        selected = {}
        attempts = []
        for attempt in (1, 2):
            call("ops/heldout_service.py", *args, "--label", label, "--attempt", attempt,
                 *(base if attempt == 1 else []))
            tag = f"{prefix}-t{attempt}"
            if label == "A0":
                break
            for name in PROTOCOL["order"]:
                rid = f"{tag}-{name}"
                score = read(runs/rid/"assembled/score.json")
                valid = score["send_valid"] and score["matched_engine"]
                attempts.append(dict(run_id=rid, valid=valid, planned=score["planned"], passes=score["passes"],
                                     drain_confirmed=score.get("drain_confirmed", False)))
                if valid:
                    selected.setdefault(name, rid)
            if len(selected) == len(PROTOCOL["order"]):
                break
        quality = runs/f"{prefix}-t1-quality"
        bases[label] = quality
        summary = read(quality/"full-summary.json")
        if label not in ("A0", "A1"):
            call("eval/frozen_pair.py", contract_path.parent/"quality-inputs", bases["A0"],
                 quality, out/f"{label}-vs-A0")
        missing = [] if label == "A0" else [k for k in PROTOCOL["order"] if k not in selected]
        results[label] = dict(selected=selected, attempts=attempts, missing=missing,
                              quality=quality.name, complete=summary["complete_observations"],
                              all_200_observed=summary["all_200_observed"])
        temp = out/"results.tmp"
        temp.write_text(json.dumps(dict(contract_sha256=digest, layouts=results), indent=2)+"\n")
        temp.replace(out/"results.json")
    if any(r["missing"] or not r["all_200_observed"] for r in results.values()):
        raise RuntimeError(f"incomplete measurements recorded in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("--sha256", required=True)
    options = parser.parse_args()
    with (ROOT/"runs/.client-queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(options.contract.resolve(), options.sha256)
