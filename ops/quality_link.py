"""Keep the next QA batch from starting on a known closed WSL forwarding port.

Only the parent between QA subprocess calls may wait. Do not suspend the clients,
change the clocks, add model calls, or run during a performance measurement.
"""
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from bound_session import DIR, ROOT, RUNS, STREAM, active_clients, ctl, units, REGEX
from transport_mode import check_tunnel


def listening():
    info=ctl("show",STREAM,"-p","MainPID","--value").strip()
    if not info.isdigit() or int(info)<1:
        return False
    result=subprocess.run(["ss","-Hlntp","sport = :18000"],capture_output=True,text=True,timeout=3)
    return any("127.0.0.1:18000 " in line and "pid="+info+"," in line for line in result.stdout.splitlines())


def owner():
    gate=RUNS/".timing-active"
    if not gate.is_file():
        return None
    target=Path(gate.read_text().strip())
    if (target.parent!=RUNS or not target.name.startswith("heldout-8f42bf7a-")
            or not target.name.endswith("-quality")):
        return None
    for unit in units():
        if REGEX.fullmatch(unit):
            main=int(ctl("show",unit,"-p","MainPID","--value").strip() or 0)
            for pid in active_clients(main):
                argv=Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                if os.fsencode(ROOT/"eval/full_quality.py") in argv and os.fsencode(target) in argv:
                    return pid,target.name
    return None


def wait_for_link(pid,name,until):
    start=time.time()
    handle=os.pidfd_open(pid)
    try:
        if owner()!=(pid,name) or listening():
            return
        signal.pidfd_send_signal(handle,signal.SIGSTOP)
        ready=False
        try:
            while time.time()<min(start+420,until):
                try:
                    if listening():
                        check_tunnel("plain")
                        time.sleep(1)
                        if listening():
                            ready=True
                            break
                except (OSError,ValueError,RuntimeError,subprocess.SubprocessError):
                    pass
                time.sleep(.75)
        finally:
            signal.pidfd_send_signal(handle,signal.SIGCONT)
        with (DIR/"quality-link-pauses.jsonl").open("a") as log:
            print(json.dumps(dict(quality=name,begin=start,stop=time.time(),port_ready=ready)),file=log)
    finally:
        os.close(handle)


def main():
    cfg=json.loads((DIR/"registration.json").read_bytes())
    end=datetime.fromisoformat(cfg["server_until"]).timestamp()-600
    if Path.cwd()!=ROOT:
        raise RuntimeError("wrong project")
    while time.time()<end and not (RUNS/".collection-complete").exists():
        try:
            gate=RUNS/".timing-active"
            if not gate.is_file() or not gate.read_text().strip().endswith("-quality"):
                time.sleep(3)
                continue
            if not listening():
                parent=owner()
                if parent:
                    wait_for_link(*parent,end)
        except (FileNotFoundError,ProcessLookupError,subprocess.TimeoutExpired):
            pass
        time.sleep(.35)


if __name__=="__main__":
    main()
