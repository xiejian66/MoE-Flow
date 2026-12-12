"""Run a prebuilt steady pressure schedule on WSL, then score its selected arrival window."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("schedule",type=Path,help="directory produced by client/steady.py")
    p.add_argument("run",type=Path)
    p.add_argument("--workload",choices=["development","formal"],required=True)
    p.add_argument("--timeout",type=float,default=120)
    p.add_argument("--lag-limit-ms",type=float,default=20)
    a=p.parse_args()
    manifest=a.schedule/"manifest.jsonl"
    config=json.loads((a.schedule/"schedule.json").read_text())
    if config["sha256"]!=hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("pressure manifest hash mismatch")
    if a.workload=="formal" and config["window_duration_s"]<600:
        raise ValueError("formal measurement window must be at least 600 seconds")
    py=sys.executable
    subprocess.run([py,ROOT/"client/formal.py",manifest,a.run,"--timeout",str(a.timeout),
                    "--window-start-s",str(config["warmup_s"]),"--window-duration-s",str(config["window_duration_s"]),
                    "--workload",a.workload],check=True)
    (a.run/"schedule.json").write_text(json.dumps(config,ensure_ascii=False,indent=2)+"\n")
    with (a.run/"replay/score.json").open("x") as f:
        subprocess.run([py,ROOT/"eval/score.py",manifest,a.run/"replay","--start-s",str(config["warmup_s"]),
                        "--duration-s",str(config["window_duration_s"]),"--lag-limit-ms",str(a.lag_limit_ms),
                        "--details",a.run/"replay/request-scores.jsonl"],check=True,stdout=f)
