"""Join available completed load screens once the relevant engine records have arrived locally."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from score import index, load, rows_from

ROOT=Path(__file__).resolve().parents[1]


def main(a):
    prior={s.get("client_run_id") for p in (ROOT/"runs").glob("*/score.json")
           if p.stat().st_size and (s:=json.loads(p.read_text())).get("matched_engine")}
    for run in sorted((ROOT/"runs").glob(a.glob or a.prefix+"-decode-r*")):
        dest=run/"engine"
        if dest.exists() or run.name in prior or not (run/"score.json").exists() or not (run/"clock-after.json").exists():
            continue
        meta=json.loads((run/"client-meta.json").read_text())
        base=json.loads((run/"score.json").read_text())
        clocks=[json.loads((run/f).read_text()) for f in ("clock-before.json","clock-after.json")]
        lo=max(c["lower_us"] for c in clocks)
        hi=min(c["upper_us"] for c in clocks)
        clients=index(load(run/"client.jsonl"))
        first=clocks[0]["probes"][-1]["server_us"]
        last=clocks[1]["probes"][0]["server_us"]
        notes=[r for path in a.tokens for r in rows_from(path)
               if first<=r["server_end_us"]<=last and r["request_id"] in clients]
        found=index(notes)
        if any(c["status"]=="success" and (rid not in found or
               len(found[rid]["token_times_us"])!=c["usage"]["completion_tokens"]) for rid,c in clients.items()):
            print(f"waiting for engine records: {run.name}")
            continue
        latest=max((r["server_us"] for r in rows_from(a.gateway_log)),default=0)
        if latest<last:
            print(f"waiting for gateway archive: {run.name}")
            continue
        if lo>hi:
            # The client and server clocks may drift. Keep per-request metrics on
            # their original timebases when a full-window mapping is unavailable.
            subprocess.run([sys.executable,ROOT/"eval/join_tokens.py",meta["command"][1],run,"--tokens",*a.tokens,
                            "--gateway-log",a.gateway_log,"--steps",*a.steps,
                            "--duration-s",str(base["window_duration_s"]),"--lag-limit-ms",str(base["lag_limit_ms"]),
                            "--out",dest],check=True)
            continue
        subprocess.run([sys.executable,ROOT/"eval/assemble.py",meta["command"][1],run,"--clock",run/"clock-before.json",
                        "--clock-after",run/"clock-after.json","--gateway-log",a.gateway_log,"--tokens",*a.tokens,
                        "--steps",*a.steps,"--duration-s",str(base["window_duration_s"]),"--lag-limit-ms",
                        str(base["lag_limit_ms"]),"--out",dest],check=True)
        with (dest/"kv-baseline.json").open("x") as f:
            subprocess.run([sys.executable,ROOT/"eval/kv_baseline.py",dest],check=True,stdout=f)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix")
    p.add_argument("--glob",help="optional explicit glob for other non-overlapping open-loop replays")
    p.add_argument("--tokens",nargs="+",type=Path,required=True)
    p.add_argument("--steps",nargs="+",type=Path,required=True)
    p.add_argument("--gateway-log",type=Path,required=True)
    main(p.parse_args())
