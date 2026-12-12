"""Limit the current WSL experiment to the user's server access window.

Run alongside the queue. Normally end the session manually with a final pull and
release check. The outer timeout keeps this experiment's transport from being
left open when the desktop connection drops. No instance, billing, or proxy API.
"""
from datetime import datetime
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/"runs"
DIR=RUNS/"server-budget-1212"
STREAM="moe-h24-stream-20261211.service"
COLLECT="moe-h24-collect-20261211.service"
REGEX=re.compile(r"moe-budget-1212-r[0-9]+\.service")


def log(event, **values):
    rec=dict(at=datetime.now().astimezone().isoformat(),event=event,**values)
    with (DIR/"session-limit.jsonl").open("a") as out:
        print(json.dumps(rec),file=out)
    print(event,values,flush=True)


def ctl(*args):
    return subprocess.run(["systemctl","--user",*args],capture_output=True,text=True,timeout=8).stdout


def units():
    txt=ctl("list-units","--type=service","--state=active,activating,deactivating",
            "--plain","--no-legend","moe-*")
    names={line.split()[0] for line in txt.splitlines() if line.strip()}
    return sorted(n for n in names if REGEX.fullmatch(n) or n in {COLLECT,STREAM})


def active_clients(pid):
    d=Path("/proc")/str(pid)
    try:
        if not pid or (d/"cwd").resolve()!=ROOT:
            return
        argv=(d/"cmdline").read_bytes().decode().split("\0")
        for child in (d/f"task/{pid}/children").read_text().split():
            yield from active_clients(int(child))
        if (Path(argv[0]).name.startswith("python") and any(
                (ROOT/k).resolve() in (ROOT/"eval/full_quality.py", ROOT/"client/formal.py")
                for k in argv[:5] if k.endswith(".py"))):
            yield pid
    except (ProcessLookupError,FileNotFoundError):
        return


def end_measurement():
    for unit in units():
        if not REGEX.fullmatch(unit):
            continue
        pid=int(ctl("show",unit,"-p","MainPID","--value").strip() or 0)
        for target in active_clients(pid):
            try:
                handle=os.pidfd_open(target)
                try:
                    if target in active_clients(pid):
                        signal.pidfd_send_signal(handle,signal.SIGINT)
                        log("deadline-interrupt-client",unit=unit,pid=target)
                finally:
                    os.close(handle)
            except ProcessLookupError:
                continue


def remaining_for_release(marker):
    # Previously admitted primary measurements include 660 s of dispatch and
    # up to 120 s for in-flight requests. Allow a final clock probe, keeping
    # 6 min to release the verified deployment and close the project tunnel.
    try:
        target=Path(marker.read_text(encoding="utf8").strip())
        if (target.name=="measure" and target.parent.parent==RUNS
                and re.fullmatch(r"formal-8f42bf7a-r[1-3]-(A1|A2|B)-t[12]",target.parent.name)):
            return 360
    except OSError:
        pass
    return 480


def close_control():
    # A control-only operation cannot open a new remote session.
    for p in (Path.home()/".ssh").glob("moe-h24-*"):
        if p.is_symlink() or not p.is_socket():
            continue
        result=subprocess.run(["ssh","-F","/dev/null","-S",str(p),"-O","exit","localhost"],
                              capture_output=True,timeout=5)
        log("control-exit",code=result.returncode)


def trim():
    (RUNS/".collection-complete").touch(exist_ok=True)
    for unit in units():
        ctl("stop","--no-block",unit)
        if unit==COLLECT:
            ctl("kill","--kill-who=main","--signal=SIGCONT",unit)
    close_control()


def main():
    if Path.cwd()!=ROOT:
        raise RuntimeError("run inside this WSL project")
    cfg=json.loads((DIR/"registration.json").read_bytes())
    end=datetime.fromisoformat(cfg["server_until"]).timestamp()
    if cfg["server_until"]!="2026-12-12T22:27:00+08:00" or time.time()>=end:
        raise RuntimeError("not the current session")
    log("attached",units=units(),pid=os.getpid(),primary_release_s=360,other_release_s=480)
    announced=False
    while True:
        left=end-time.time()
        if (DIR/"session-closed.json").is_file() and not units():
            log("manual-close-verified")
            return
        if left<=120:
            for _ in range(3):
                trim()
                time.sleep(3)
                if not units():
                    break
            log("transport-deadline",active=units())
            return
        if left<=480 and (RUNS/".timing-active").is_file() and left<=remaining_for_release(RUNS/".timing-active"):
            if not announced:
                log("time-reserved-for-release")
                announced=True
            end_measurement()
        time.sleep(5 if left<500 else 15)


if __name__=="__main__":
    main()
