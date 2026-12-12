"""Resume a pre-registered evaluation without reopening the choice of models."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from evidence_io import publish
from freeze_contract import bind, save, seal, sha
from paired_rounds import until_free, verify_sources
from select_variants import selection


def receipt(path):
    digest = sha(path)
    publish(path.with_suffix(".sha256"), f"{digest}  {path}\n".encode())
    return digest


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    choice, sealed, contract = (directory / name for name in ("choice.json", "selection.json", "contract.json"))
    if not sealed.exists():
        if contract.exists() or any(directory.glob("holdout-*")) or (directory/"quality-inputs").exists():
            raise ValueError("cannot select a new configuration after held-out inputs appeared")
        if not choice.exists():
            save(choice, selection())
        elif selection() != json.loads(choice.read_bytes()):
            raise ValueError("pre-seal development evidence differs from the saved choice")
        receipt(choice)
        with (directory.parent/".network-io.lock").open("a") as network:
            fcntl.flock(network, fcntl.LOCK_EX)
            until_free()
            seal(SimpleNamespace(choice=choice, out=sealed))
    data = json.loads(sealed.read_bytes())
    if data["choice_sha256"] != receipt(choice):
        raise ValueError("saved configuration no longer matches the sealed choice")
    digest = receipt(sealed)
    verify_sources(data)
    if not contract.exists():
        bind(SimpleNamespace(selection=sealed, sha256=digest, out=contract))
    bound = json.loads(contract.read_bytes())
    if bound.get("selection_sha256") != digest or any(bound.get(k) != v for k, v in data.items()):
        raise ValueError("bound evaluation contract differs from the sealed configuration")
    return contract, receipt(contract)


def main():
    runs = Path("runs")
    with (runs/".dev-layouts.lock").open("a") as dev, (runs/".client-queue.lock").open("a") as queue:
        for file in (dev, queue):
            fcntl.flock(file, fcntl.LOCK_EX)
        if (runs/".timing-active").exists():
            raise RuntimeError("an active measurement marker exists")
        if not (runs/"S2-ep6-compare-01/stopped").is_file() or not (runs/"A0-reference-pairs-01/summary.csv").stat().st_size:
            raise RuntimeError("development or reference comparisons are incomplete")
        contract, digest = prepare(runs/"frozen-01")
        subprocess.run([sys.executable, "client/archive_inputs.py", "--contract", contract], check=True)
    os.execv(sys.executable, [sys.executable, "-u", "-B", "ops/frozen_run.py", str(contract), "--sha256", digest])


if __name__ == "__main__":
    main()
