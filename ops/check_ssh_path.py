"""A bounded transport diagnostic on the configured project host, outside timing windows."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]


def one(mode, size, timeout):
    # Same destination, strict pinned host key and WSL identity as the real project.
    # Override only the SSH proxy and multiplexing options for this child process.
    script=(ROOT/"ops/remote.sh").read_text().splitlines()
    if not script[-1].startswith("exec ssh ") or "StrictHostKeyChecking=yes" not in "\n".join(script):
        raise ValueError("unexpected project transport wrapper")
    choices="-o ProxyCommand=none " if mode=="direct" else ""
    opts="-S none -o ControlMaster=no -o Compression=no -o ConnectTimeout=12 "
    script[-1]=script[-1].replace("exec ssh ","exec ssh "+choices+opts,1)
    started=datetime.now(timezone.utc).isoformat()
    before=time.monotonic()
    result=dict(mode=mode,started=started,requested_bytes=size,status="unknown",received_bytes=0)
    try:
        p=subprocess.run(["bash","-s","--",f"head -c {size} /dev/zero"],
            input=("\n".join(script)+"\n").encode(),capture_output=True,timeout=timeout,
            cwd=ROOT,env=dict(os.environ,LC_ALL="C"))
        result["received_bytes"]=p.stdout.count(b"\0")
        if p.returncode==0 and p.stdout==bytes(size):
            result["status"]="complete"
        else:
            errors=p.stderr.lower()
            result["status"]=next((s for s in ("timed out","connection refused","network is unreachable",
                "host key verification failed","connection reset","broken pipe","connection closed",
                "permission denied") if s.encode() in errors),"transfer_error")
    except subprocess.TimeoutExpired as e:
        result.update(status="timeout",received_bytes=(e.stdout or b"").count(b"\0"))
    result["elapsed_s"]=time.monotonic()-before
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--size",type=int,choices=[1048576,8388608],default=1048576)
    a=parser.parse_args()
    a.output.parent.mkdir(exist_ok=True,parents=True)
    with (ROOT/"runs/.network-io.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (ROOT/"runs/.timing-active").exists() or (ROOT/"runs/frozen-01/selection.json").exists():
            raise RuntimeError("only run before sealing and outside measurements")
        with a.output.open("x") as f:
            for idx,mode in enumerate(("direct","socks","socks","direct")):
                record=one(mode,a.size,20 if a.size==1048576 else 35)
                print(json.dumps(record),file=f,flush=True)
                print(record["mode"],record["status"],record["received_bytes"],round(record["elapsed_s"],2),flush=True)
                if idx==0 and record["status"]!="complete":
                    break
