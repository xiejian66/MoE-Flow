"""Isolated WSL EP diagnostics after the clean client has drained. Arm on eight active decodes."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import urllib.request


BASE = "/workspace/moe/high-concurrency-20261211"
STEPS = 8


def arm(service, prefix):
    run = Path(BASE)/"runs"/service
    env = dict(l.split("=",1) for l in (run/"launch.env").read_text().splitlines())
    pid = (run/"serve.pid").read_text().strip()
    cmd = (run/"command.txt").read_text()
    if (env["layout"] not in {"ep7","ep8"} or env["port"]!="18101" or
            Path(f"/proc/{pid}/fd/1").resolve() != run/"serve.log" or
            "--profiler-config" not in cmd or "--disable-prefix-caching" not in cmd):
        raise ValueError("expected a matching clean EP service with the profiler configured")
    if any((run/"trace").glob(prefix+"_*.gz")):
        raise FileExistsError(prefix)
    streams = {p:p.open() for p in run.glob("steps-*.jsonl")}
    for f in streams.values():
        f.seek(0,2)
    latest, streak = {}, {}
    deadline=time.monotonic()+90
    print("ready",flush=True)
    while time.monotonic() < deadline:
        for p in run.glob("steps-*.jsonl"):
            if p not in streams:
                streams[p]=p.open()
            f=streams[p]
            while True:
                offset=f.tell()
                line=f.readline()
                if not line.endswith("\n"):
                    f.seek(offset)
                    break
                row=json.loads(line)
                rank=row["pid"]
                latest[rank]=row
                consistent=(row["prefill_rows"]==row["waiting"]==row["preemptions"]==0 and
                            row["decode_requests"]==row["running"]==row["decode_rows"]>0)
                streak[rank]=streak.get(rank,0)+1 if consistent else 0
        if (sum(r["decode_requests"] for r in latest.values())==8 and
                min(streak.values())>=4 and
                max(r["server_us"] for r in latest.values())-min(r["server_us"] for r in latest.values())<300_000):
            break
        time.sleep(.004)
    else:
        raise TimeoutError(str(latest))
    start_ns=time.monotonic_ns()
    wall_ns=time.time_ns()
    end_ns=time.monotonic_ns()
    before=end_ns//1000
    payload=json.dumps(dict(profile_prefix=prefix,max_iterations=STEPS)).encode()
    req=urllib.request.Request("http://127.0.0.1:18101/start_profile",data=payload,
                               headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=90) as response:
        response.read()
    print(json.dumps(dict(service=service,prefix=prefix,latest=latest,streak=streak,
                          arm_request_us=before,armed_us=time.monotonic_ns()//1000,
                          host_wall_ns=wall_ns,host_monotonic_ns=[start_ns,end_ns],
                          iterations=STEPS)),flush=True)


def prepare(length):
    src=Path(f"runs/K0-aux-context-pair-input-01/ctx-{length}.jsonl")
    sha=hashlib.sha256(src.read_bytes()).hexdigest()
    if sha != json.loads((src.parent/"manifests.json").read_text())[str(length)]["sha256"]:
        raise ValueError("changed K0 source")
    rows=list(map(json.loads,src.read_bytes().splitlines()))
    if len(rows)!=8 or any(r["max_tokens"]!=512 or not length-3<=r["input_tokens"]<=length for r in rows):
        raise ValueError("expected eight matched 512-output prompts")
    for i,r in enumerate(rows):
        r["request_id"]=f"k0-ep-ctx{length}-{i}"
    d=Path("runs/K0-EP-context-input-01")
    d.mkdir(exist_ok=True)
    path=d/src.name
    payload="".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in rows).encode()
    if not path.exists():
        path.write_bytes(payload)
    if path.read_bytes()!=payload:
        raise ValueError("changed K0 EP input")
    return path, {r["request_id"]:r["input_tokens"] for r in rows}


def diagnostic(service, length, attempt):
    manifest, lengths=prepare(length)
    tag=f"K0-{service.split('-')[0]}-ctx{length}-{attempt:02d}"
    out=Path("runs")/tag
    if (out/"complete").exists():
        return
    out.mkdir(exist_ok=False)
    sys.path.insert(0,str(Path("client").resolve()))
    from drain import observe
    if not observe(out/"initial-state.jsonl",120):
        raise RuntimeError("expected an idle service")
    st=json.loads((out/"initial-state.jsonl").read_bytes().splitlines()[-1])["state"]
    if st["policy"]!="static" or [r["name"] for r in st["replicas"]]!=["main"]:
        raise RuntimeError("expected G16 single-main")
    remote=["bash","ops/remote.sh"]
    cmd=shlex.join(["/usr/bin/python3","-",service,"--arm",tag])
    p=subprocess.Popen([*remote,cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    try:
        p.stdin.write(Path(__file__).read_text())
        p.stdin.close()
        if p.stdout.readline().strip()!="ready":
            raise RuntimeError("failed to arm EP diagnostic")
        subprocess.run([sys.executable,"client/replay.py",str(manifest),"--model","qwen","--clock","raw",
                        "--workload","diagnostic","--timeout","180","--out",str(out/"replay")],check=True)
        p.wait(timeout=125)
        if p.returncode:
            raise RuntimeError(f"arm returned {p.returncode}")
        record=json.loads(p.stdout.read())
        (out/"armed.json").write_text(json.dumps(record,indent=2)+"\n")
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait(timeout=15)
        subprocess.run([*remote,"curl -fsS --max-time 180 -X POST http://127.0.0.1:18101/stop_profile"],
                       check=p.returncode==0)
    if not observe(out/"final-state.jsonl",120):
        raise RuntimeError("EP diagnostic did not drain")
    rows=list(map(json.loads,(out/"replay/client.jsonl").read_bytes().splitlines()))
    if (len(rows)!=8 or {r["request_id"] for r in rows}!=set(lengths) or
            any(r["status"]!="success" or r["usage"]["completion_tokens"]!=512 or
                r["usage"]["prompt_tokens"]!=lengths[r["request_id"]] for r in rows)):
        raise RuntimeError("diagnostic client lengths or completion differ")
    n=int(service.split("-")[1][-1])
    trace=Path("runs")/service/"trace"
    trace.mkdir(parents=True,exist_ok=True)
    subprocess.run(["rsync","-rlt","--partial-dir=.rsync-partial","--timeout=90",
                    "-e","bash ops/rsync-ssh.sh",f"moe:{BASE}/{trace}/{tag}_*.pt.trace.json.gz",
                    str(trace)+"/"],check=True)
    paths=sorted(trace.glob(tag+"_*.pt.trace.json.gz"))
    if len(paths)!=n:
        raise ValueError(f"missing {n-len(paths)} traces")
    subprocess.run(["gzip","-t",*map(str,paths)],check=True)
    (out/"complete").write_text(service+"\n")
    print(tag, "eight complete streams and",n,"rank traces",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service",choices=("A1-ep8-clean-02","A2-ep7-clean-02"))
    parser.add_argument("--arm")
    parser.add_argument("--length",choices=(128,4096),type=int,nargs="+",default=[128,4096])
    parser.add_argument("--attempt",type=int,default=1)
    args=parser.parse_args()
    if args.arm:
        if not re.fullmatch(r"K0-A[12]-ctx(?:128|4096)-[0-9]+",args.arm):
            raise ValueError("unexpected EP profile prefix")
        arm(args.service,args.arm)
    else:
        with open("runs/.client-queue.lock","a") as a, open("runs/.network-io.lock","a") as b:
            fcntl.flock(a,fcntl.LOCK_EX)
            fcntl.flock(b,fcntl.LOCK_EX)
            if Path("runs/.timing-active").exists():
                raise RuntimeError("another measurement is active")
            for length in args.length:
                diagnostic(args.service,length,args.attempt)
