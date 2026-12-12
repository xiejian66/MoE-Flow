"""Measure single-GPU pinned transfers on local NUMA CPUs and inspect all peer directions."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def query(columns, device=None):
    cmd = ["nvidia-smi", "--query-gpu="+columns, "--format=csv,noheader,nounits"]
    if device is not None:
        cmd += ["-i",str(device)]
    return list(csv.reader(subprocess.check_output(cmd, text=True).splitlines(), skipinitialspace=True))


def cpulist(ranges):
    result=set()
    for group in ranges.strip().split(","):
        lo,*hi=map(int,group.split("-"))
        result.update(range(lo,hi[0]+1 if hi else lo+1))
    return result


def sample(index):
    (_,uuid,bus), = query("index,uuid,pci.bus_id",index)
    device=Path("/sys/bus/pci/devices")/bus[-12:].lower()
    numa=int((device/"numa_node").read_text())
    cpus=cpulist((device/"local_cpulist").read_text()) & os.sched_getaffinity(0)
    if not cpus or numa < 0:
        raise RuntimeError(f"cannot establish NUMA affinity for {bus}")
    os.sched_setaffinity(0,cpus)
    os.environ["CUDA_VISIBLE_DEVICES"]=uuid
    import torch
    torch.cuda.set_device(0)
    size=32*1024*1024
    host=torch.full((size,),13,pin_memory=True,dtype=torch.uint8)
    gpu=torch.empty_like(host,device="cuda")
    for direction,dest,src in (("H2D",gpu,host),("D2H",host,gpu)):
        for _ in range(12):
            dest.copy_(src,non_blocking=True)
        torch.cuda.synchronize()
        dest.fill_(29)
        torch.cuda.synchronize()
        before=torch.cuda.Event(enable_timing=True)
        after=torch.cuda.Event(enable_timing=True)
        before.record()
        for _ in range(80):
            dest.copy_(src,non_blocking=True)
        after.record()
        (generation,width),=query("pcie.link.gen.current,pcie.link.width.current",index)
        pending=not after.query()
        after.synchronize()
        ms=before.elapsed_time(after)
        if not host.is_pinned() or not bool(torch.all(dest==13).item()):
            raise ValueError("pinned copy verification failed")
        print(json.dumps(dict(index=index,uuid=uuid,bus=bus,numa=numa,cpus=sorted(cpus),
            direction=direction,copy_bytes=size,iterations=80,warmup=12,pinned=True,
            elapsed_ms=ms,decimal_GB_s=size*80/(ms*1e6),gen=int(generation),
            width=int(width),link_query_completed_while_copy_pending=pending,
            wall_ns=time.time_ns())), flush=True)


def all_devices():
    devices=query("index,uuid,pci.bus_id,memory.used")
    if [int(r[0]) for r in devices]!=list(range(8)) or any(int(r[3])>30 for r in devices):
        raise RuntimeError("expected the eight reserved GPUs to be idle")
    for i in range(8):
        subprocess.run([sys.executable,__file__,"--card",str(i)],check=True)
    os.environ["CUDA_VISIBLE_DEVICES"]=",".join(r[1] for r in devices)
    import torch
    if torch.cuda.device_count()!=8:
        raise RuntimeError("CUDA enumeration mismatch")
    print(json.dumps(dict(physical_order=[r[1] for r in devices],
        peer_access={f"{i}->{j}":bool(torch.cuda.can_device_access_peer(i,j))
                     for i in range(8) for j in range(8) if i!=j})),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--card",type=int,choices=range(8))
    a=p.parse_args()
    if a.card is None:
        all_devices()
    else:
        sample(a.card)
