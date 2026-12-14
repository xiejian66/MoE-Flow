"""Optional proof run. Ask the actual CUDA workers for counts *outside* the timed window."""
import json
import os
from pathlib import Path
import threading
import time


def instrument(module):
    original = module.event
    started = set()

    def logged(name, *args, **kwargs):
        original(name,*args,**kwargs)
        if name=="hit" and os.getpid() not in started:
            started.add(os.getpid())
            threading.Thread(target=monitor,args=(Path(os.environ["MOE_EVENT_DIR"]),
                             kwargs["device"]), daemon=True, name="b1-count").start()
    module.event = logged


def monitor(folder, device):
    seen = None
    control = folder/"count-request"
    while True:
        time.sleep(.4)
        if not control.is_file():
            continue
        label = control.read_text().strip()
        if not label or label==seen:
            continue
        seen = label
        import torch
        from kernel.runtime import Native
        with torch.cuda.device(device):
            counts=Native().counts()
        out=folder/f"counts-{label}-{os.getpid()}.json"
        temp=out.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(pid=os.getpid(),device=device,counts=counts)))
        temp.replace(out)


def snapshot(folder, label, expected):
    tmp=folder/"count-request.tmp"
    tmp.write_text(label)
    tmp.replace(folder/"count-request")
    until=time.monotonic()+6
    while True:
        files=list(folder.glob(f"counts-{label}-*.json"))
        if len(files)>=expected or time.monotonic()>until:
            return {r["pid"]:r["counts"] for r in (json.loads(f.read_bytes()) for f in files)}
        time.sleep(.15)


def delta(before,after,expected):
    values={pid:{k:v-before[pid].get(k,0) for k,v in counts.items()}
            for pid,counts in after.items() if pid in before}
    return dict(per_pid=values, verified=(len(values)==expected and all(
        sum(v.values())>0 and min(v.values())>=0 for v in values.values())))
