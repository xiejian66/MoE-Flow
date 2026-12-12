"""Sample the physical eight GPUs and cgroup during a project service's lifetime."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import time


FIELDS = ["index", "uuid", "pci.bus_id", "memory.used", "utilization.gpu",
          "pcie.link.gen.current", "pcie.link.width.current", "clocks.sm", "power.draw"]


def sample(pid, interval, out):
    proc = Path(f"/proc/{pid}")
    initial = (proc / "stat").read_text().split(") ")[1].split()[19]
    with out.open("x", encoding="utf8", buffering=1) as log:
        due = time.monotonic()
        while proc.exists():
            try:
                state = (proc / "stat").read_text().split(") ")[1].split()
            except FileNotFoundError:
                break
            if state[0] == "Z" or state[19] != initial:
                break
            t0 = time.monotonic_ns() // 1000
            cli = subprocess.run(["nvidia-smi", "--query-gpu="+",".join(FIELDS),
                                  "--format=csv,noheader,nounits"], capture_output=True,
                                 text=True, timeout=15)
            record = dict(start_us=t0, end_us=time.monotonic_ns()//1000,
                          cgroup_memory_bytes=int(Path("/sys/fs/cgroup/memory.current").read_text()))
            if cli.returncode:
                record["error"] = cli.stderr
            else:
                record["gpus"] = [dict(zip(FIELDS, row)) for row in csv.reader(cli.stdout.splitlines(),
                                                                               skipinitialspace=True)]
            print(json.dumps(record), file=log)
            due = max(due + interval, time.monotonic())
            time.sleep(max(0, due - time.monotonic()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    proc = p.add_mutually_exclusive_group(required=True)
    proc.add_argument("--pid", type=int)
    proc.add_argument("--pid-file", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--interval", type=float, default=2)
    args = p.parse_args()
    if args.interval <= 0:
        p.error("interval must be positive")
    sample(args.pid or int(args.pid_file.read_text()), args.interval, args.out)
