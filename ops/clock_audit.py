"""Compare WSL time bases against one live server's monotonic clock on a persistent connection."""
import argparse
import http.client
import json
import time
from pathlib import Path


def local():
    return {key:time.clock_gettime_ns(value)//1000 for key,value in {
        "mono":time.CLOCK_MONOTONIC, "raw":time.CLOCK_MONOTONIC_RAW,
        "wall":time.CLOCK_REALTIME, "boot":time.CLOCK_BOOTTIME}.items()}


def main(args):
    if not args.summarize:
        capture(args)
    with args.out.open() as f:
        probes = [r for line in f if "server_us" in (r:=json.loads(line))]
    if len(probes) < 3:
        raise ValueError("need three successful probes")
    a,b = probes[1], probes[-1]
    dur = (b["server_us"]-a["server_us"])/1e6
    summary = []
    for k in a["before"]:
        delta = ((b["before"][k]+b["after"][k])-(a["before"][k]+a["after"][k]))/2e6
        summary.append(dict(clock=k,elapsed_s=delta,server_elapsed_s=dur,ratio=delta/dur))
    print(json.dumps(summary,indent=2))


def capture(args):
    with args.out.open("x", buffering=1) as f:
        conn = http.client.HTTPConnection("127.0.0.1", 18000, timeout=5)
        for i in range(args.count):
            before = local()
            try:
                conn.request("GET","/state")
                response = conn.getresponse()
                data = json.loads(response.read())
                after = local()
                print(json.dumps(dict(index=i,before=before,after=after,
                                      server_us=data["server_us"])),file=f)
            except (OSError,http.client.HTTPException,ValueError,KeyError) as e:
                print(json.dumps(dict(index=i,error=repr(e))),file=f)
                conn.close()
            time.sleep(args.interval)
        conn.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--count",type=int,default=13)
    p.add_argument("--interval",type=float,default=4)
    p.add_argument("--summarize",action="store_true",help="only re-read the completed local probe log")
    main(p.parse_args())
