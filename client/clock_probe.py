"""Retry a short clock probe during transient SSH reconnects, preserving retry diagnostics."""
import json
from pathlib import Path
import subprocess
import sys
import time


def probe(output,samples=3):
    script=Path(__file__).resolve().parents[1]/"ops/clock_sync.py"
    command=[sys.executable,script,"--clock","raw","--samples",str(samples),"--out",output]
    if output.exists():
        raise FileExistsError(output)
    deadline=time.monotonic()+600
    attempt=0
    while (remaining:=deadline-time.monotonic())>0:
        attempt+=1
        try:
            done=subprocess.run(command,capture_output=True,text=True,timeout=remaining)
            if not done.returncode:
                return
            error,code=done.stderr,done.returncode
        except subprocess.TimeoutExpired as exc:
            error,code=f"probe exceeded ten-minute retry budget: {exc}",None
        with output.with_suffix(".errors.jsonl").open("a") as f:
            print(json.dumps({"attempt":attempt,"wall_time_ns":time.time_ns(),"exit":code,"error":error}),file=f)
        time.sleep(max(0,min(attempt,10,deadline-time.monotonic())))
    raise RuntimeError(f"clock probes failed; see {output.with_suffix('.errors.jsonl')}")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--samples",type=int,default=3)
    a=p.parse_args()
    probe(a.output,a.samples)
