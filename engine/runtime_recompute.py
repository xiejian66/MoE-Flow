"""Recompute the local runtime evidence and compare it to the archived JSON and CSV files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


RUNS = Path("runs")
ROUTES = [RUNS / name for name in ("A3-ep6-routes-01", "A2-ep7-routes-01",
                                   "A1-ep8-routes-01", "A0-ep8-routes-01")]
SERVICES = [RUNS / name for name in ("A0-ep8-graph-01", "A1-ep8-clean-02",
                                     "A2-ep7-clean-02", "A3-ep6-graph-01")]


def run(script, *args):
    cmd = [sys.executable, "-B", "-X", "utf8", Path("engine") / (script + ".py"), *args]
    subprocess.run(cmd, check=True)


def normalized(path):
    if path.suffix == ".json":
        return json.loads(path.read_bytes())
    with path.open(encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.reader(fp))
    if "source" in rows[0]:
        col = rows[0].index("source")
        for row in rows[1:]:
            row[col] = row[col].replace("\\", "/")
    return rows


def routes(out):
    for service in ROUTES:
        folder = service.name + "-request"
        (out / folder).mkdir()
        run("route_audit", service, out / folder / "audit.json")
        yield folder, "audit.json"
    folder = "EP-cold-route-pairs-01"
    (out / folder).mkdir()
    run("route_pair", *ROUTES, "--out", out / folder / "all.json")
    run("capacity", *SERVICES, "--out", out / folder / "startup.csv")
    yield folder, "all.json"
    yield folder, "startup.csv"
    pair = "A1-A0-cold-route-01"
    run("route_position", *ROUTES[2:], out / pair)
    for name in ("summary.json", "assignments.csv", "positions.csv", "layers.csv"):
        yield pair, name


def k0(out):
    for service in SERVICES[1:3]:
        tag = "K0-" + service.name[:2]
        scopes = tag + "-attention-context-01"
        comm = tag + "-collectives-01"
        run("ep_attention", service, RUNS / (tag + "-ctx128-01"),
            RUNS / (tag + "-ctx4096-01"), out / scopes)
        run("ep_collectives", out / scopes, out / comm)
        for name in ("comparison.json", "decode-scopes.csv"):
            yield scopes, name
        for name in ("summary.json", "passes.csv", "collectives.csv"):
            yield comm, name


def k1(out):
    folder = "K1-ta-attention-context-01"
    services = [RUNS / f"K1-pp2-ta-{dtype}-{kind}-01" for dtype in ("bf16", "fp8")
                for kind in ("clean", "diag")]
    run("kv_attention", services[1], RUNS / "K1-ta-bf16-ctx4096-trace-01",
        RUNS / "K1-ta-fp8-ctx4096-trace-01", out / folder,
        "--long-service", services[3], "--labels", "bf16", "fp8")
    run("kv_budget", *services, "--out", out / folder / "kv-budget.json")
    for name in ("comparison.json", "decode-attention.csv", "kv-budget.json"):
        yield folder, name


def ep6(out):
    folder = "A3-A4-ep6-transport-01"
    run("ep6_pair", out / folder)
    for name in ("comparison.json", "passes.csv", "common.csv", "physical-ranks.csv"):
        yield folder, name


def hw0(out):
    folder = "HW0-refresh-01-handoff"
    (out / folder).mkdir()
    run("hw0_audit", RUNS / "HW0-refresh-01", out / folder / "audit.json")
    yield folder, "audit.json"


if __name__ == "__main__":
    groups = {f.__name__: f for f in (routes, k0, k1, ep6, hw0)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=list(groups), default=list(groups))
    args = parser.parse_args()
    if not RUNS.is_dir() or not Path("engine/runtime_recompute.py").is_file():
        parser.error("run in the project root")
    with TemporaryDirectory(prefix="moe-runtime-") as tmp:
        for key in dict.fromkeys(args.groups):
            for folder, name in groups[key](Path(tmp)):
                archive = RUNS / folder / name
                if normalized(archive) != normalized(Path(tmp) / folder / name):
                    raise ValueError(f"recomputation disagrees with {archive}")
                print(hashlib.sha256(archive.read_bytes()).hexdigest(), archive.as_posix(), sep="  ", flush=True)
