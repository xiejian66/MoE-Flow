"""Sequential absolute-rate screens for a single active WSL service, one GPU slot."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from clock_probe import probe
from drain import observe
from finish_dev_round import finish

ROOT = Path(__file__).resolve().parents[1]


def main(a):
    base=ROOT/"runs/client-input-v1"
    py=sys.executable
    rates=list(a.rates)
    for idx, rate in enumerate(rates):
        tag=format(rate, "g").replace(".", "p")
        manifest=base / f"dev-decode-n{a.requests}-i{a.input_cap}-o{a.output_cap}-r{tag}.jsonl"
        if not manifest.exists():
            subprocess.run([py,ROOT/"client/manifest.py","--split","development","--mode","decode",
                            "--rps",str(rate),"--limit",str(a.requests),"--input-cap",str(a.input_cap),
                            "--output-cap",str(a.output_cap),"--out",manifest],check=True)
        run=ROOT/"runs"/f"{a.run_id}-decode-r{tag}"
        if not run.exists():
            preflight=run.with_name(run.name+"-preflight")
            if preflight.exists():
                preflight=run.with_name(f"{run.name}-preflight-{time.time_ns()}")
            preflight.mkdir()
            if not observe(preflight/"initial-state.jsonl",a.timeout):
                raise RuntimeError(f"replicas did not drain before screen: {preflight}")
            probe(preflight/"clock-before.json")
            subprocess.run([py,ROOT/"client/replay.py",manifest,"--workload","development","--model","qwen",
                            "--clock","raw","--out",run,"--timeout",str(a.timeout)],check=True)
            for path in preflight.iterdir():
                path.rename(run/path.name)
            preflight.rmdir()
        finish(run,manifest,"development",a.requests/rate,a.lag_limit_ms)
        result=json.loads((run/"score.json").read_text())
        print(json.dumps({"rate":rate,"pass_ratio":result["pass_ratio"],"send_valid":result["send_valid"],
                          "run_id":run.name}),flush=True)
        if idx==0 and a.lower_if_failed and result["send_valid"] and result["pass_ratio"]<.95:
            rates.insert(1,rate/2)
        drain=run/"drain.jsonl"
        if drain.exists():
            records=[json.loads(l) for l in drain.read_text().splitlines()]
            if records and records[-1].get("drained"):
                continue
            drain=run/f"drain-recovery-{time.time_ns()}.jsonl"
        if not observe(drain,a.timeout):
            raise RuntimeError(f"replicas did not drain after screen: {run}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_id")
    p.add_argument("--rates",nargs="+",type=float,default=[.1,.25,.5,1,2])
    p.add_argument("--lower-if-failed",action="store_true")
    p.add_argument("--requests",type=int,default=8)
    p.add_argument("--input-cap",type=int,default=128)
    p.add_argument("--output-cap",type=int,default=256)
    p.add_argument("--timeout",type=float,default=120)
    p.add_argument("--lag-limit-ms",type=float,default=20)
    a=p.parse_args()
    if min(a.rates)<=0 or a.requests<1:
        p.error("positive rate and count required")
    main(a)
