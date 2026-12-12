"""Finish scoring one completed WSL replay without resending its requests."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from score import index, rows_from


def main(schedule_dir, run, gateway, services):
    schedule_path=schedule_dir/"schedule.json"
    config=json.loads(schedule_path.read_text())
    manifest=schedule_dir/"manifest.jsonl"
    client=run/"replay"
    meta=json.loads((client/"client-meta.json").read_text())
    if config["sha256"]!=meta["manifest_sha256"] or hashlib.sha256(manifest.read_bytes()).hexdigest()!=config["sha256"]:
        raise ValueError("original replay and selected schedule hashes differ")
    if index(list(rows_from(manifest))).keys()!=index(list(rows_from(client/"client.jsonl"))).keys():
        raise ValueError("replay has missing or unexpected terminal records")
    target=run/"schedule.json"
    if target.exists() and json.loads(target.read_text())!=config:
        raise ValueError("run directory already contains another schedule")
    if not target.exists():
        with target.open("xb") as f:
            f.write(schedule_path.read_bytes())
    if not (client/"score.json").exists():
        result=subprocess.run([sys.executable,"eval/score.py",manifest,client,"--start-s",str(config["warmup_s"]),
            "--duration-s",str(config["window_duration_s"]),"--lag-limit-ms","20","--details",
            client/"request-scores.jsonl"],check=True,capture_output=True)
        (client/"score.json").write_bytes(result.stdout)
    if not (run/"engine/score.json").exists():
        subprocess.run([sys.executable,"eval/recover_window.py",run,"--gateway",gateway,"--services",*services,
                        "--wait-s","180","--sync-after-s","80"],check=True,stdout=subprocess.DEVNULL)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("schedule","run","gateway"):
        parser.add_argument(name,type=Path)
    parser.add_argument("services",type=Path,nargs="+")
    args=parser.parse_args()
    main(args.schedule,args.run,args.gateway,args.services)
