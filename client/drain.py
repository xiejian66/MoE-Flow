"""Poll the WSL gateway for a fresh, empty state on every replica and persist each observation."""
import argparse
import json
from pathlib import Path
import time
import urllib.request


def observe(path,timeout):
    deadline=time.monotonic()+timeout
    with path.open("x") as f:
        while True:
            row={"wsl_start_us":time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)//1000}
            try:
                with urllib.request.urlopen("http://127.0.0.1:18000/state",timeout=5) as response:
                    state=json.load(response)
                reps=state["replicas"]
                drained=bool(reps) and all(r["pending_requests"]==r["active"]==0 and
                    0<=state["server_us"]-r["sample_us"]<=2_000_000 and
                    r["metrics"].get("num_requests_running")==r["metrics"].get("num_requests_waiting")==0 for r in reps)
                row.update(state=state,drained=drained)
            except (OSError,ValueError,KeyError,TypeError) as e:
                row.update(drained=False,error=f"{type(e).__name__}: {e}")
            row["wsl_end_us"]=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)//1000
            print(json.dumps(row),file=f,flush=True)
            if row["drained"] or time.monotonic()>=deadline:
                return row["drained"]
            time.sleep(1)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--timeout",type=float,default=120)
    a=p.parse_args()
    raise SystemExit(0 if observe(a.output,a.timeout) else 1)
