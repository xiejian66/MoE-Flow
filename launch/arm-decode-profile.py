"""On the server, arm the torch profiler only after every requested stream has decoded."""
import argparse
import json
from pathlib import Path
import time
import urllib.request


def main(a):
    root=Path("/workspace/moe/high-concurrency-20261211/runs")/a.service
    paths=list((root/"pp-stage-events").glob("forward-0-*.jsonl"))
    if len(paths)!=1:
        raise ValueError("expected one PP2 stage-zero event stream")
    lengths=dict((s.split("=")[0],int(s.split("=")[1])) for s in a.request)
    observed={}
    history=[]
    deadline=time.monotonic()+a.timeout
    with paths[0].open(encoding="utf-8") as fp:
        fp.seek(0,2)
        print("ready",flush=True)
        while len(observed)<len(lengths):
            if time.monotonic()>deadline:
                raise TimeoutError(f"not all streams have begun decode: {sorted(observed)}")
            line=fp.readline()
            if not line:
                time.sleep(.005)
                continue
            r=json.loads(line)
            for internal,offset,n in r["schedule"]:
                for rid,prompt in lengths.items():
                    if internal.startswith("chatcmpl-"+rid+"-") and offset>=prompt:
                        observed.setdefault(rid,{"step":r["stage_step"],"offset":offset})
            history.append([r["stage_step"],r["prefill_rows"],r["decode_rows"]])
    payload=json.dumps({"profile_prefix":a.tag,"max_iterations":a.iterations}).encode()
    req=urllib.request.Request("http://127.0.0.1:18102/start_profile",data=payload,
                               headers={"Content-Type":"application/json"})
    before=time.monotonic_ns()//1000
    with urllib.request.urlopen(req,timeout=90) as response:
        response.read()
    print(json.dumps({"service":a.service,"tag":a.tag,"observed":observed,"last_steps":history[-12:],
                      "arm_request_us":before,"armed_us":time.monotonic_ns()//1000,"iterations":a.iterations}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("service")
    p.add_argument("tag")
    p.add_argument("request",nargs="+")
    p.add_argument("--iterations",type=int,default=24)
    p.add_argument("--timeout",type=float,default=100)
    main(p.parse_args())
