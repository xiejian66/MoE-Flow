"""Record WSL pre/post clock alignment and protect the formal replay from background sync."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
from clock_probe import probe
from drain import observe

ROOT = Path(__file__).resolve().parents[1]


def main(a):
    a.run.mkdir(parents=True,exist_ok=False)
    gate = ROOT/"runs/.timing-active"
    def call(script,*args):
        subprocess.run([sys.executable,ROOT/script,*args],check=True)
    with (ROOT/"runs/.network-io.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        # The OS releases flock on process death. Replace a stale advisory marker.
        gate.write_text(str(a.run.resolve())+"\n")
        try:
            if not observe(a.run/"initial-state.jsonl",a.timeout):
                raise RuntimeError("gateway was not confirmed empty before replay")
            probe(a.run/"clock-before.json",7)
            window=["--window-start-s",str(a.window_start_s),"--window-duration-s",str(a.window_duration_s)] if a.window_duration_s else []
            call("client/replay.py",a.manifest,"--out",a.run/"replay","--workload",a.workload,
                 "--clock","raw","--model",a.model,"--timeout",str(a.timeout),*window)
            observe(a.run/"drain.jsonl",a.timeout)
            probe(a.run/"clock-after.json",7)
        finally:
            gate.unlink(missing_ok=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("--model",default="qwen")
    p.add_argument("--workload",choices=["formal","development"],default="formal")
    p.add_argument("--timeout",type=float,required=True)
    p.add_argument("--window-start-s",type=float,default=0)
    p.add_argument("--window-duration-s",type=float)
    main(p.parse_args())
