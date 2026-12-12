"""Finish post-replay observations after a network interruption, without submitting completed SSE requests again."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from clock_probe import probe


def finish(run,expected_plan=None,expected_workload=None,duration_s=None,lag_limit_ms=20):
    meta=json.loads((run/"client-meta.json").read_text())
    plan=Path(meta["command"][1])
    if (expected_plan and plan.resolve()!=expected_plan.resolve()) or (expected_workload and meta["workload"]!=expected_workload):
        raise ValueError("existing replay belongs to a different workload")
    if hashlib.sha256(plan.read_bytes()).hexdigest() != meta["manifest_sha256"]:
        raise ValueError("replay manifest differs")
    rows=[json.loads(line) for line in plan.read_text().splitlines()]
    observations=[json.loads(line) for line in (run/"client.jsonl").read_text().splitlines()]
    if len(observations)!=len(rows) or {r["request_id"] for r in observations}!={r["request_id"] for r in rows}:
        raise ValueError("a partial client replay requires a separate failure audit")
    if not (run/"clock-after.json").exists():
        if meta.get("client_boot_id") and Path("/proc/sys/kernel/random/boot_id").read_text().strip()!=meta["client_boot_id"]:
            raise ValueError("the original client clock epoch ended before the post-replay probe")
        probe(run/"clock-after.json")
    if meta["workload"]=="quality":
        nll=run/"nll.jsonl"
        if not nll.exists():
            subprocess.run([sys.executable,"eval/nll.py",plan,"--model",meta["model"],"--out",nll],check=True)
        if len(nll.read_text().splitlines())!=len(rows):
            raise ValueError("partial likelihood file retained for a quality-only missing-data audit")
        if not (run/"clock-quality-end.json").exists(): probe(run/"clock-quality-end.json")
        result=run/"quality.json"
        argv=["eval/quality.py",plan,run/"client.jsonl","--nll",nll,"--rows",run/"quality-rows.jsonl"]
    else:
        result=run/"score.json"
        duration=duration_s if duration_s is not None else rows[-1]["arrival_offset_us"]/1e6+.5
        argv=["eval/score.py",plan,run,"--duration-s",str(duration),"--lag-limit-ms",str(lag_limit_ms),"--details",run/"request-scores.jsonl"]
    if not result.exists() or not result.stat().st_size:
        tmp=result.with_suffix(".tmp")
        with tmp.open("w") as f:
            subprocess.run([sys.executable,*argv],stdout=f,check=True)
        tmp.replace(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--workload")
    args=parser.parse_args()
    finish(args.run,args.manifest,args.workload)
