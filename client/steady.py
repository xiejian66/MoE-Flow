"""Build a fixed arrival schedule and a separate measurement window for each pressure level."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from decimal import Decimal


def main(a):
    rate=Decimal(str(a.rate))
    total=(a.warmup_s+a.duration_s)*rate
    if total!=total.to_integral_value() or a.warmup_s*rate!=int(a.warmup_s*rate):
        raise ValueError("choose integral arrivals at warmup and stop boundaries")
    a.out.mkdir(parents=True,exist_ok=False)
    plan=a.out/"manifest.jsonl"
    command=[sys.executable,str(Path(__file__).with_name("manifest.py")),"--split",a.split,"--mode","decode",
             "--limit",str(int(total)),"--input-cap","128","--output-cap","256","--rps",str(rate),"--out",str(plan)]
    subprocess.run(command,check=True)
    counts={"window":0,"warmup":0}
    with plan.open() as f:
        for line in f:
            r=json.loads(line)
            if r["input_tokens"]>128 or r["max_tokens"]!=256:
                raise ValueError("workload shape differs")
            counts["window" if r["arrival_offset_us"]>=a.warmup_s*1_000_000 else "warmup"]+=1
    meta={"split":a.split,"offered_rate":float(rate),"target_k":a.target_k,"warmup_s":a.warmup_s,
          "window_duration_s":a.duration_s,"arrivals":counts,"sha256":hashlib.sha256(plan.read_bytes()).hexdigest(),
          "workload":"short prompt / fixed decode length","output_cap":256,"input_cap":128,
          "generation_command":command}
    (a.out/"schedule.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(meta))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=["development","validation","holdout"],required=True)
    p.add_argument("--rate",type=float,required=True)
    p.add_argument("--target-k",type=int,required=True)
    p.add_argument("--warmup-s",type=int,required=True)
    p.add_argument("--duration-s",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if not math.isfinite(a.rate) or min(a.rate,a.duration_s,a.target_k)<=0 or a.warmup_s<0:
        p.error("supply a finite positive rate, window and target, and nonnegative warmup")
    main(a)
