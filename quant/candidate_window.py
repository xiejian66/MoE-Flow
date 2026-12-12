"""Run or suspend the isolated Q1 CPU converter only within non-timed windows."""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

BASE=Path("/workspace/moe/high-concurrency-20261211")
SRC="/workspace/moe/models/Qwen3-30B-A3B-Instruct-2507"
RUN=BASE/"runs"/"Q1-mse-full-01"
TARGET=BASE/"qwen-experts-w4-mse"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action", choices=["resume","pause","status"])
    args=p.parse_args()
    if TARGET.exists():
        print("completed"); return
    RUN.mkdir(exist_ok=True)
    pidfile=RUN/"pid"
    if not pidfile.exists():
        if args.action!="resume":
            print("pending"); return
        command=["ionice","-c3","nice","-n","12","/workspace/moe/venv/bin/python","quant/convert.py",
                 SRC,str(TARGET),"--method","mse","--threads","8"]
        with (RUN/"convert.log").open("xb") as out:
            proc=subprocess.Popen(command,cwd=BASE,stdin=subprocess.DEVNULL,stdout=out,
                                  stderr=subprocess.STDOUT,start_new_session=True)
        pidfile.write_text(str(proc.pid))
        (RUN/"command.json").write_text(json.dumps(command))
        pid=proc.pid
    else:
        pid=int(pidfile.read_text())
        cmdline=Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        if b"quant/convert.py" not in cmdline or os.fsencode(TARGET) not in cmdline:
            raise RuntimeError("PID does not identify the recorded converter")
        if args.action!="status":
            os.kill(pid,signal.SIGCONT if args.action=="resume" else signal.SIGSTOP)
            if args.action=="pause":
                for _ in range(100):
                    if "T (stopped)" in Path(f"/proc/{pid}/status").read_text():
                        break
                    time.sleep(.05)
                else:
                    raise RuntimeError("pause unconfirmed")
    state=next(s.strip() for s in Path(f"/proc/{pid}/status").read_text().splitlines() if s.startswith("State:"))
    record=dict(action=args.action,epoch_s=time.time(),state=state,pid=pid)
    with (RUN/"windows.jsonl").open("a") as out:
        print(json.dumps(record),file=out)
    print(record)

if __name__=="__main__":
    main()
