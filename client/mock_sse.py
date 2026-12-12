"""Loopback mock for transport/clock checks with deterministic SSE edge cases."""
import argparse
import asyncio
import json
import time
from pathlib import Path
from aiohttp import web


def main(args):
    log = args.log.open("x", buffering=1)
    async def chat(request):
        body = await request.json()
        rid = request.headers["X-Request-Id"]
        case = rid.split("-")[-1]
        if case == "reject":
            raise web.HTTPTooManyRequests()
        response = web.StreamResponse(headers={"Content-Type":"text/event-stream"})
        await response.prepare(request)
        async def event(obj):
            await response.write(("data: "+json.dumps(obj)+"\n\n").encode())
        def choice(delta, finish=None):
            return {"choices":[{"index":0,"delta":delta,"finish_reason":finish}]}
        await response.write(b": heartbeat\n\n")
        await event(choice({"role":"assistant"}))
        times = []
        for i in range(1 if case=="single" else 3):
            await asyncio.sleep(.01)
            times.append(time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)//1000)
            if case!="merged":
                await event(choice({"content":"甲"}))
        if case=="merged":
            await event(choice({"content":"甲甲甲"}))
        await event(choice({},"stop"))
        await event({"choices":[],"usage":{"completion_tokens":len(times),"prompt_tokens":int(request.headers["X-Prompt-Tokens"])}})
        if case!="lost":
            await response.write(b"data: [DONE]\n\n")
        print(json.dumps({"request_id":rid,"token_times_us":times,"server_end_us":time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)//1000}),file=log)
        return response
    app=web.Application()
    app.router.add_post("/v1/chat/completions",chat)
    web.run_app(app,host="127.0.0.1",port=args.port)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log",type=Path,required=True)
    p.add_argument("--port",type=int,default=18764)
    main(p.parse_args())
