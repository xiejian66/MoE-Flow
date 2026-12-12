"""Bracket one WSL model replay with the vLLM development-only torch profiler."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from layout import ROOT, remote


def round_trip(a):
    armed=[]
    payload=json.dumps(dict(profile_prefix=a.out.name, max_iterations=a.steps))
    if a.out.exists():
        raise FileExistsError(a.out)
    try:
        for port in a.ports:
            remote(f"curl --max-time 60 --fail --silent --show-error -X POST "
                   f"-H 'Content-Type: application/json' --data {shlex.quote(payload)} "
                   f"http://127.0.0.1:{port}/start_profile")
            armed.append(port)
        subprocess.run([sys.executable,ROOT/"client/replay.py",a.manifest,"--clock","raw",
                        "--model","qwen","--workload","development","--out",a.out],check=True)
    finally:
        failures=[]
        for port in armed:
            try:
                remote(f"curl --max-time 180 --fail --silent --show-error -X POST "
                       f"http://127.0.0.1:{port}/stop_profile")
            except subprocess.CalledProcessError:
                failures.append(port)
        if failures:
            raise RuntimeError(f"trace stop returned an error on {failures}; inspect server logs")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--ports",type=int,nargs="+",choices=[18101,18102],required=True)
    p.add_argument("--steps",type=int,default=4)
    round_trip(p.parse_args())
