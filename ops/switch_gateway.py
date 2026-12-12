"""Switch the WSL tunnel's backend policy after all requests in the old gateway drain."""
import argparse
import json
import re
import shlex
import subprocess
import time
import urllib.request
from pathlib import Path

from layout import GATE, ROOT, remote, sync_gateway


def state():
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with http.open("http://127.0.0.1:18000/state", timeout=15) as resp:
        return json.load(resp)


def switch(a):
    for rid in (a.previous, a.new):
        if not re.fullmatch("[A-Za-z][A-Za-z0-9_-]*",rid):
            raise ValueError("invalid gateway run ID")
    if (ROOT/"runs/.timing-active").exists():
        raise ValueError("formal run in progress")
    replicas = [s.split(",") for s in a.replica]
    if not all(len(r)==3 and 18101<=int(r[1])<=18104 and int(r[2])>0 for r in replicas):
        raise ValueError("invalid replica")
    old = state()
    if any(r["active"] or r["pending_prompt"] for r in old["replicas"]):
        raise RuntimeError("prior gateway still has requests")
    sync_gateway()
    cmd = ["bash", "ops/start-gateway.sh", a.new,"--policy",a.policy]
    plan = getattr(a, "diagnostic_arrivals", None)
    if plan is not None:
        cmd += ["--diagnostic-arrivals", json.dumps(plan, separators=(",", ":"))]
    for spec in a.replica:
        cmd += ["--replica",spec]
    if a.calibration:
        cfg = json.loads(a.calibration.read_text())
        if any(r[0] not in cfg for r in replicas):
            raise ValueError("missing replica calibration")
        path = "calibration-"+a.new+".json"
        subprocess.run(["bash",str(ROOT/"ops/remote.sh"),
                        f"cd {GATE} && set -C && cat > {path}"], input=a.calibration.read_bytes(),check=True)
        cmd += ["--calibration",path]
    if a.policy in ("deadline", "guarded-backlog") and not a.calibration:
        raise ValueError("deadline policy requires measured calibration")
    remote(f"set -eu; cd {GATE}; test ! -e runs/{a.new}; "
           f"bash ops/stop-gateway.sh {a.previous}; {shlex.join(cmd)}")
    for _ in range(10):
        try:
            new = state()
        except OSError:
            time.sleep(.5)
            continue
        if (new["policy"] == a.policy and [r["name"] for r in new["replicas"]] == [r[0] for r in replicas]
                and new.get("diagnostic_arrivals") == (len(plan) if plan is not None else None)):
            d=ROOT/"runs"/a.new
            d.mkdir(parents=True,exist_ok=True)
            (d/"wsl-entry.json").write_text(json.dumps(new,indent=2))
            print(json.dumps(new))
            return
        time.sleep(.5)
    raise RuntimeError("new gateway did not verify from WSL")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous")
    p.add_argument("new")
    p.add_argument("--replica",action="append",required=True)
    p.add_argument("--policy",choices=["static","backlog","deadline","guarded-backlog"],default="static")
    p.add_argument("--calibration",type=Path)
    switch(p.parse_args())
