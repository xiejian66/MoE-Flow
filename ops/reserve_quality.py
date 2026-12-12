"""Give registered QA a larger time reserve after a complete primary block.

Entry point for a stopped queue. It never starts a measurement while another
driver holds either project lock. All launch, scoring, recovery, and trial
selection functions come from the original sealed driver.
"""
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import time

from budget_run import (RUNS, ROOT, check_saved, main as resume, prepare, read, slots,
                        supplementary, valid, verify_sources)
from evidence_io import publish


def eligible(contract, digest, rows, block):
    """Require a complete prefix. Do not condition on throughput, quality or losses."""
    plan = [(i, name, item) for i, name, item in slots(contract,"primary") if i <= block]
    if block not in (1, 2) or len(plan) != 3 * block:
        raise ValueError("unexpected primary block")
    selected = []
    previous = 0
    for row in rows:
        if len(selected) == len(plan):
            raise ValueError("new block already opened")
        i, name, item = plan[len(selected)]
        attempt = previous+1
        expected = (digest, "primary", i, name, item["sha256"],
                    f"formal-{digest[:8]}-r{i}-{name}-t{attempt}")
        actual = tuple(row[k] for k in ("contract_sha256","phase","round","label",
                                       "manifest_sha256","run_id"))
        if attempt > 2 or expected != actual:
            raise ValueError("attempt does not match the sealed queue")
        if valid(row):
            selected.append((row,item))
            previous = 0
        else:
            previous = attempt
    if len(selected) != len(plan):
        raise ValueError("unfinished primary block")
    return selected


def check_release(directory):
    receipt = read(directory/"shutdown.json")
    memory = receipt["memory_used_mib"]
    if (not (directory/"stopped").is_file() or receipt["run_id"] != directory.name or
            set(memory) != {str(i) for i in range(8)} or
            not all(0 <= v <= 30 for v in memory.values())):
        raise ValueError("incomplete eight-GPU release")


def checkpoint():
    if Path.cwd()!=ROOT or (RUNS/".timing-active").exists():
        raise RuntimeError("another active trial or wrong working directory")
    config = RUNS/"server-budget-1212/quality-reserve.json"
    with (RUNS/".dev-layouts.lock").open("a") as dev, (RUNS/".client-queue.lock").open("a") as queue:
        for lock in (dev, queue):
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (RUNS/".timing-active").exists() or (RUNS/".collection-complete").exists():
            raise RuntimeError("measurement active or server already released")
        rule = read(config)
        path = RUNS/"frozen-01/contract.json"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != rule["contract_sha256"]:
            raise ValueError("wrong contract for the QA reserve")
        contract = read(path)
        b = contract["server_budget"]
        until = datetime.fromisoformat(b["collect_by"]).timestamp()
        if time.time() >= until:
            raise RuntimeError("server budget expired")
        journal = RUNS/f"paired-{digest[:12]}/results.jsonl"
        raw = journal.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        block = rule["after_primary_block"]
        selected = eligible(contract,digest,rows,block)
        for entry in rows:
            check_release(RUNS/entry["run_id"])
        if any(RUNS.glob(f"formal-{digest[:8]}-r{block+1}-*/layout.json")):
            raise ValueError("another primary deployment already exists")
        if prepare(path.parent) != (path,digest):
            raise ValueError("sealed contract changed")
        verify_sources(contract)
        for row, item in selected:
            check_saved(contract,digest,row,ROOT/item["path"])
        proof = dict(contract_sha256=digest, completed=[x["run_id"] for x,_ in selected],
                     journal_sha256=hashlib.sha256(raw).hexdigest(),
                     decision_sha256=hashlib.sha256(config.read_bytes()).hexdigest())
        publish(config.with_name("quality-checkpoint.json"),(json.dumps(proof,indent=2)+"\n").encode())
        print("PRIMARY CHECKPOINT", proof["completed"], flush=True)
        if not supplementary(contract, path, digest, b["quality_order"], until):
            print("No time for a further quality service", flush=True)
            return
    # The stock driver reconciles all previously published runs, skips successful
    # slots and quality deployments, and continues in the original order.
    if time.time() < until:
        resume()


if __name__ == "__main__":
    checkpoint()
