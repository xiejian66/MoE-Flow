"""Restart an exited PP2 process on vacant devices, preserving its parent settings."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

from switch_aux import BASE, baseline_env, listening


def recover(old, new, mode, diag):
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in (old, new)):
        raise ValueError("invalid run ID")
    root = BASE/"runs"
    previous = json.loads((root/old/"handover.json").read_bytes())
    if (root/new).exists() or previous["new"] != old:
        raise ValueError("expected distinct previous and new run IDs")
    pid = int((root/old/"serve.pid").read_text())
    if Path(f"/proc/{pid}/cmdline").exists() and Path(f"/proc/{pid}/cmdline").read_bytes():
        raise RuntimeError("the previous server PID is still active")
    if not listening(18101) or listening(18102):
        raise RuntimeError("expected the main replica alone")
    used = subprocess.check_output(["nvidia-smi", "-i", "1,2", "--query-gpu=memory.used",
                                    "--format=csv,noheader,nounits"], text=True).splitlines()
    if len(used) != 2 or any(int(n) >= 300 for n in used):
        raise RuntimeError(f"PP2 GPUs still occupied: {used}")
    model = previous["model"]
    settings, command_sha = baseline_env(root/previous["baseline"], model)
    settings.update(MOE_PP_MODE=mode, MOE_PP_BACKEND="bitmap", MOE_PROFILE=settings["MOE_PP_BASE_PROFILE"])
    if diag:
        settings.update(MOE_PP_TRACE_DIR=str(root/new/"pp-rows"), MOE_PROFILE="1")
    env = {k:v for k,v in os.environ.items() if not k.startswith("MOE_")}
    env.update(settings)
    cmd = ["bash", "launch/serve.sh", new, "pp2", model]
    start = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=BASE, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=True)
    for _ in range(600):
        if proc.poll() is not None:
            raise RuntimeError(f"new service exited with {proc.returncode}; inspect the new run")
        if listening(18102):
            break
        time.sleep(1)
    else:
        raise TimeoutError(new)
    rec = dict(current=old, new=new, model=model, baseline=previous["baseline"], baseline_command_sha256=command_sha,
               old_pid=pid, new_pid=proc.pid, command=cmd, env=settings, prestart_gpu_used_mib=used,
               readiness_s=time.monotonic()-start, recovery="previous PP2 had exited", main_ready=listening(18101))
    (root/new/"handover.json").write_text(json.dumps(rec,indent=2)+"\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("mode",choices=["native","C0","C1","C2","C3"])
    p.add_argument("--diag",action="store_true")
    a = p.parse_args()
    recover(a.old,a.new,a.mode,a.diag)
