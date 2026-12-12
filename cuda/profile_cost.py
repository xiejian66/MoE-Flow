"""Run warmed profiler OFF/ON waves on the same live auxiliary PP2 process from WSL."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo/"ops"))
from layout import remote


def clock():
    return int(remote("python3 -c 'import time; print(time.monotonic_ns() // 1000)'").strip())


def control(action, tag):
    body = json.dumps(dict(profile_prefix=tag, max_iterations=40)) if action=="start" else "{}"
    command = (f"curl --silent --show-error --fail --max-time 180 -X POST -H 'Content-Type: application/json' "
               f"--data {shlex.quote(body)} http://127.0.0.1:18102/{action}_profile")
    before = time.monotonic_ns()
    remote(command)
    return (time.monotonic_ns()-before)/1e6


def replay(manifest, folder, profile=False):
    checks = dict(input_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  profiler_iterations=40 if profile else 0)
    expected = [json.loads(line)["request_id"] for line in manifest.read_bytes().splitlines()]
    if folder.exists():
        raise FileExistsError(folder)
    if profile:
        checks["wsl_start_profile_roundtrip_ms"] = control("start",folder.name)
    try:
        checks["server_begin_us"] = clock()
        subprocess.run([sys.executable,"client/replay.py",manifest,"--clock","raw","--model","qwen",
                        "--workload","development","--out",folder],check=True)
        checks["server_end_us"] = clock()
    finally:
        if profile:
            checks["wsl_stop_profile_roundtrip_ms"] = control("stop",folder.name)
    rows = [json.loads(line) for line in (folder/"client.jsonl").read_bytes().splitlines()]
    checks["verified_client_ids"] = [r["request_id"] for r in rows]
    checks["all_requests_successful"] = (sorted(checks["verified_client_ids"])==sorted(expected) and
                                        all(r["status"]=="success" and r["done"] for r in rows))
    (folder/"checked-client.json").write_text(json.dumps(checks,indent=2)+"\n")
    if not checks["all_requests_successful"]:
        raise RuntimeError(f"incomplete profiler control wave: {folder}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=["C0","C1","C2","C3","C4"])
    a = p.parse_args()
    base = Path("runs")
    manifest = base/"A5-trace-plan/A5-PP2-concurrent12.jsonl"
    replay(base/"client-input-v1/codec-preflight.jsonl",base/f"{a.mode}-PP2-profiler-warm-01")
    replay(manifest,base/f"{a.mode}-PP2-profiler-off-01")
    replay(manifest,base/f"{a.mode}-PP2-concurrent12-trace-01",profile=True)
