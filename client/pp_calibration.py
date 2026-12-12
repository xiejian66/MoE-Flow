"""Serial auxiliary-replica requests for PP stage timing; this is an instrumentation run."""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import aiohttp
from manifest import Chat, DEFAULT, doc_id, section
from replay import dump,request
import replay
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"gateway"))
from serve import Replica,static_replica


def make(a):
    chat=Chat(DEFAULT/"tokenizer")
    docs=[r for line in (DEFAULT/"data/multifieldqa_zh.jsonl").read_text().splitlines()
          if section(doc_id((r:=json.loads(line))["context"]))=="development"]
    replicas=[Replica("main",18101,3),Replica("aux",18102,1)]
    with a.manifest.open("x") as f:
        for i,n in enumerate([64,128,256,512,1024]):
            for rep in range(3):
                r=docs[3*i+rep]
                messages,ids,_=chat.fit(chat.encode(r["context"]),"文中主要介绍了什么？",n)
                idx=0
                while True:
                    rid=f"{a.replica}-stage-{n}-{rep}-{idx}"
                    if static_replica(replicas,rid).name==a.replica:
                        break
                    idx+=1
                row={"request_id":rid,"messages":messages,"input_tokens":len(ids),"input_target":n,"max_tokens":2,
                     "ignore_eos":True,"doc_id":doc_id(r["context"]),"arrival_offset_us":0}
                f.write(dump(row)+"\n")


def mixed(a):
    source=[json.loads(line) for line in a.mixed_from.read_text().splitlines()]
    replicas=[Replica("main",18101,3),Replica("aux",18102,1)]
    by_length={n:[r for r in source if abs(r["input_tokens"]-n)<=2] for n in (64,128,256,512,1024)}
    lengths=[64,128]*4+[128,256,512,1024,256,512,1024,128]
    due=[i*.08 for i in range(8)]+[1.2,1.7,2.2,2.7,3.2,3.7,4.2,4.7]
    with a.manifest.open("x") as f:
        for i,(n,t) in enumerate(zip(lengths,due)):
            r=by_length[n][i%len(by_length[n])]
            nonce=0
            while True:
                rid=f"aux-diag-mix-{i}-{nonce}"
                if static_replica(replicas,rid).name=="aux":
                    break
                nonce+=1
            print(dump(dict(r,request_id=rid,source_request_id=r["request_id"],arrival_offset_us=round(t*1e6),
                            max_tokens=256 if i<8 else 16,ignore_eos=True)),file=f)


def budget(a):
    """Inject separated prefill probes while replenishing a group of decoding streams."""
    source=[json.loads(line) for line in a.budget_from.read_text().splitlines()]
    replicas=[Replica("main",18101,3),Replica("aux",18102,1)]
    sizes=(64,128,256,512) if a.low_streams else (128,256,512,1024)
    by_length={n:[r for r in source if r["input_target"]==n] for n in (64,*sizes)}
    timeline=[]
    if a.low_streams:
        for wave,streams in enumerate((1,2,4)):
            start=wave*55_000_000
            for j in range(streams):
                timeline.append((start+j*50_000,"decode",64,2304))
            for j in range(48):
                timeline.append((start+2_000_000+j*700_000,"probe",sizes[j%4],1))
    else:
        for i in range(64):
            timeline.append((1_000_000 + i*960_000,"probe",sizes[i%4],2))
        for wave in range(16):
            for i in range(8 if wave==0 else 4):
                timeline.append((wave*4_000_000+i*55_000,"decode",64,256))
    with a.manifest.open("x") as f:
        for i,(due,role,n,output) in enumerate(sorted(timeline)):
            r=by_length[n][i%len(by_length[n])]
            nonce=0
            while True:
                group="budget-low" if a.low_streams else "budget"
                rid=f"aux-{group}-{role}-{i}-{nonce}"
                if static_replica(replicas,rid).name=="aux":
                    break
                nonce+=1
            print(dump(dict(r,request_id=rid,source_request_id=r["request_id"],arrival_offset_us=due,
                            max_tokens=output,ignore_eos=True,training_role=role)),file=f)


def preflight(a):
    with a.preflight_from.open() as f:
        row=json.loads(next(f))
    replicas=[Replica("main",18101,3),Replica("aux",18102,1)]
    nonce=0
    while static_replica(replicas,f"pp-codec-preflight-{nonce}").name!="aux":
        nonce+=1
    row.update(source_request_id=row["request_id"],request_id=f"pp-codec-preflight-{nonce}",
               max_tokens=16,ignore_eos=True,arrival_offset_us=0)
    with a.manifest.open("x") as f:
        print(dump(row),file=f)


async def send(a):
    replay.CLOCK=time.CLOCK_MONOTONIC_RAW
    trace=aiohttp.TraceConfig()
    async def sent(session,ctx,params):
        ctx.trace_request_ctx["send_us"]=replay.now()
    trace.on_request_headers_sent.append(sent)
    async with aiohttp.ClientSession(trace_configs=[trace],timeout=aiohttp.ClientTimeout(total=None)) as s:
        with a.out.open("x") as f:
            for line in a.manifest.read_text().splitlines():
                row=json.loads(line)
                body=dump({"model":"qwen","messages":row["messages"],"temperature":0,"max_tokens":2,
                           "ignore_eos":True,"stream":True,"stream_options":{"include_usage":True}}).encode()
                await request(s,a.endpoint,row,body,replay.now(),f,90)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("--out",type=Path,help="omit to create the deterministic calibration manifest")
    p.add_argument("--endpoint",default="http://127.0.0.1:18000/v1/chat/completions")
    p.add_argument("--replica",choices=["aux","main"],default="aux",help="static 3:1 target when building a calibration plan")
    generators=p.add_mutually_exclusive_group()
    generators.add_argument("--mixed-from",type=Path,help="build an auxiliary-only mixed-shape diagnostic using the serial stage-fit manifest")
    generators.add_argument("--budget-from",type=Path,help="use development stage-fit inputs for a mixed cost-model training sweep")
    p.add_argument("--low-streams",action="store_true",help="three sections with 1, 2 and 4 long decoders in budget training")
    generators.add_argument("--preflight-from",type=Path,help="use the first development prompt for a fixed auxiliary codec warmup")
    a=p.parse_args()
    if a.out and (a.mixed_from or a.budget_from or a.preflight_from):
        p.error("build and send are separate operations")
    if a.out:
        asyncio.run(send(a))
    elif a.mixed_from:
        mixed(a)
    elif a.budget_from:
        budget(a)
    elif a.preflight_from:
        preflight(a)
    else:
        make(a)
