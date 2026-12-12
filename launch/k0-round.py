"""Run one fixed-context PP2 diagnostic from WSL after the GPU slot has been assigned."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"client"))
from drain import observe


def run(a):
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+",s) for s in (a.service,a.out.name)):
        raise ValueError("invalid service or diagnostic id")
    rows=[json.loads(l) for l in a.manifest.read_text(encoding="utf-8").splitlines()]
    if len(rows)!=8 or len({r["request_id"] for r in rows})!=8:
        raise ValueError("expected eight distinct fixed requests")
    a.out.mkdir(parents=True,exist_ok=False)
    if not observe(a.out/"initial-state.jsonl",120):
        raise RuntimeError("could not drain both endpoints")
    with (a.out/"initial-state.jsonl").open() as f:
        selected=json.loads(f.readlines()[-1])["state"]
    if selected["policy"]!="static" or [r["name"] for r in selected["replicas"]]!=["main","aux"]:
        raise RuntimeError("expected static main/aux before PP2 capture")
    command=["/usr/bin/python3","launch/arm-decode-profile.py",a.service,a.out.name,
             *(f"{r['request_id']}={r['input_tokens']}" for r in rows)]
    remote=["bash",str(ROOT/"ops/remote.sh")]
    armer=subprocess.Popen([*remote,"cd /workspace/moe/high-concurrency-20261211 && "+shlex.join(command)],
                           stdout=subprocess.PIPE,text=True)
    armed=False
    try:
        if armer.stdout.readline().strip()!="ready":
            raise RuntimeError("remote collector failed before accepting a request")
        subprocess.run([sys.executable,str(ROOT/"client/replay.py"),str(a.manifest),
                        "--clock","raw","--workload","diagnostic","--model","qwen","--timeout","180",
                        "--out",str(a.out/"replay")],check=True)
        output,_=armer.communicate(timeout=120)
        if armer.returncode:
            raise RuntimeError(f"remote decode arming exited {armer.returncode}")
        (a.out/"armed.json").write_text(json.dumps(json.loads(output),indent=2)+"\n")
        armed=True
    finally:
        if armer.poll() is None:
            armer.terminate()
            armer.wait(timeout=15)
        subprocess.run([*remote,"curl -sS --fail-with-body -m 180 -X POST http://127.0.0.1:18102/stop_profile"],
                       check=armed)
    if not observe(a.out/"final-state.jsonl",120):
        raise RuntimeError("PP2 did not drain")
    completions=[json.loads(l) for l in (a.out/"replay/client.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(completions)!=len(rows) or any(r["status"]!="success" or r["usage"]["completion_tokens"]!=512 for r in completions):
        raise RuntimeError("one or more measured requests did not complete its 512-token stream")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("service")
    p.add_argument("manifest",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    with (ROOT/"runs/.network-io.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(args)
