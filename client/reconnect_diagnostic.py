"""Run one separately recorded mixed replay after an observed SSH transport failure."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def diagnose(original_tag, prefix, suite):
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+",s) for s in (original_tag,prefix)):
        raise ValueError("expected run prefixes")
    original = Path(f"runs/{original_tag}-{suite}")
    output = Path(f"runs/{prefix}-{suite}")
    failures = [json.loads(s) for s in (original/"client.jsonl").read_text().splitlines()]
    transport = ("ClientConnectorError:", "ClientOSError:", "ServerDisconnectedError:",
                 "ClientConnectionResetError:", "ClientPayloadError:")
    impacted = [r["request_id"] for r in failures if r["status"]=="failure" and
                r.get("error","").startswith(transport)]
    if not impacted or output.exists():
        return
    # The run directory is unique. Never replay after a scored delay or model failure.
    source = json.loads((original/"client-meta.json").read_text())
    env = dict(os.environ, MOE_DIAGNOSTIC="1")
    unit = "moe-h24-stream-20261211.service"
    systemd = subprocess.run(["systemctl","--user","show",unit,"-p","ActiveState","-p","NRestarts",
                              "-p","ExecMainStartTimestamp"],capture_output=True,text=True,check=True).stdout
    if "ActiveState=active" not in systemd.splitlines():
        raise RuntimeError(f"WSL tunnel not active: {systemd}")
    subprocess.run(["flock","-x","runs/.network-io.lock","bash","client/dev_round.sh",prefix,suite],
                   env=env,check=True)
    subprocess.run([sys.executable,"client/drain.py",output/"drain.jsonl"],check=True)
    result = json.loads((output/"client-meta.json").read_text())
    if result["manifest_sha256"] != source["manifest_sha256"] or result["workload"] != "diagnostic":
        raise ValueError("unexpected recovery diagnostic protocol")
    (output/"reconnect.json").write_text(json.dumps(dict(original=str(original),transport_failure_ids=impacted,
             original_manifest_sha256=source["manifest_sha256"],systemd_unit=unit,systemd_state=systemd),indent=2)+"\n")
    # Restrict to this model's short diagnostic interval, including the original failure.
    with (output/"wsl-tunnel-journal.txt").open("w") as sink:
        subprocess.run(["journalctl","--user","-u",unit,"--no-pager","-o","short-iso",
                        "--since",f"@{source['wall_anchor_us']//1000000-10}"],
                       stdout=sink,stderr=subprocess.STDOUT)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",help="variant name for the recovery diagnostic")
    parser.add_argument("--primary-tag",help="prefix of the original mixed run, defaults to MODE-fixed-raw-01")
    parser.add_argument("--suite",choices=["mixed","validation-mixed"],default="mixed")
    args=parser.parse_args()
    diagnose(args.primary_tag or f"{args.mode}-fixed-raw-01",f"{args.mode}-fixed-reconnect-01",args.suite)
