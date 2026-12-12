"""WSL diagnostic: close an actual response after three visible content blocks."""
import argparse
import asyncio
import json
import time
from pathlib import Path
import aiohttp


def now():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)//1000


async def main(a):
    row=json.loads(a.seed.read_text().splitlines()[0])
    body={"messages":row["messages"],"model":"qwen","ignore_eos":True,"temperature":0,"max_tokens":1024,"stream":True}
    rec={"request_id":a.request_id,"input_tokens":row["input_tokens"],"chunks":[],"start_us":now(),"clock":"raw"}
    hdr={"X-Request-Id":a.request_id,"X-Prompt-Tokens":str(row["input_tokens"])}
    with a.out.open("x") as f:
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=40)) as s:
                async with s.post(a.endpoint,json=body,headers=hdr) as resp:
                    resp.raise_for_status()
                    async for line in resp.content:
                        if not line.startswith(b"data: ") or line.strip()==b"data: [DONE]":
                            continue
                        for c in json.loads(line[6:]).get("choices",[]):
                            text=c["delta"].get("content")
                            if text:
                                rec["chunks"].append(dict(at_us=now(),text=text))
                        if len(rec["chunks"])>=3:
                            rec["close_us"]=now()
                            resp.close()
                            break
            if "close_us" not in rec:
                raise RuntimeError("response ended before cancellation point")
        finally:
            print(json.dumps(rec,ensure_ascii=False),file=f)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--request-id",required=True)
    p.add_argument("--endpoint",default="http://127.0.0.1:18000/v1/chat/completions")
    asyncio.run(main(p.parse_args()))
