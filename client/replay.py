"""WSL open-loop chat replay. Records header-send time and each complete SSE event."""
import argparse
import asyncio
import hashlib
import json
import math
import platform
import resource
import sys
import time
from pathlib import Path

import aiohttp

CLOCK = time.CLOCK_MONOTONIC

def now():
    return time.clock_gettime_ns(CLOCK) // 1000


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


async def wait_until(target):
    while (remaining := target-now()) > 0:
        await asyncio.sleep(min(.25,remaining/1e6))


async def sample_window(args, origin):
    from urllib.parse import urlsplit
    url=urlsplit(args.endpoint)
    state_url=f"{url.scheme}://{url.netloc}/state"
    start=origin+round(args.window_start_s*1e6)
    stop=start+round(args.window_duration_s*1e6)
    due={origin, start, stop}
    due.update(range(origin,stop,15_000_000))
    for edge in (start,stop):
        due.update(edge+delta*1_000_000 for delta in (-4,-2,1,3))
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as session:
        with (args.out/"window-probes.jsonl").open("x") as out:
            for target in sorted(t for t in due if t>=origin-1_000_000):
                await wait_until(target)
                rec={"target_us":target,"start_us":now()}
                try:
                    async with session.get(state_url) as resp:
                        resp.raise_for_status()
                        rec["server_us"]=(await resp.json())["server_us"]
                except (OSError,ValueError,TimeoutError,aiohttp.ClientError,asyncio.TimeoutError) as e:
                    rec["error"]=str(e)
                rec["end_us"]=now()
                print(dump(rec),file=out,flush=True)


async def request(session, endpoint, row, body, origin, output, timeout):
    scheduled = origin + row["arrival_offset_us"]
    rec = {"request_id": row["request_id"], "scheduled_us": scheduled,
           "dispatch_us": now(), "send_us": None, "input_tokens": row["input_tokens"],
           "chunks": [], "status": "incomplete", "done": False}
    headers = {"Content-Type": "application/json", "X-Request-Id": row["request_id"],
               "X-Prompt-Tokens": str(row["input_tokens"])}
    current = asyncio.current_task()
    async def expire():
        await wait_until(rec["dispatch_us"] + round(timeout*1e6))
        rec["status"] = "timeout"
        current.cancel()
    watchdog = asyncio.create_task(expire())
    try:
        async with session.post(endpoint, data=body, headers=headers, trace_request_ctx=rec,
                                allow_redirects=False) as response:
            rec["http_status"] = response.status
            if response.status != 200:
                raise ValueError((await response.content.read(4096)).decode(errors="replace"))
            if response.content_type != "text/event-stream":
                raise ValueError(f"Expected SSE, received {response.content_type}")
            stream_id = response.headers.get("X-Stream-Id")
            if stream_id:
                rec["stream_id"] = stream_id
                body_bytes = 0
            data = []
            async for line in response.content:
                if stream_id:
                    body_bytes += len(line)
                line = line.decode("utf-8").rstrip("\r\n")
                if line.startswith("data:"):
                    data.append(line[5:].removeprefix(" "))
                if line or not data:
                    continue
                seen = now()
                event = "\n".join(data)
                data.clear()
                if event == "[DONE]":
                    rec["done"] = True
                    if stream_id:
                        rec["done_end_byte"] = body_bytes
                    break
                event = json.loads(event)
                if event.get("error"):
                    raise ValueError(str(event["error"]))
                if event.get("usage"):
                    rec["usage"] = event["usage"]
                for choice in event.get("choices", []):
                    if choice.get("finish_reason"):
                        rec["finish_reason"] = choice["finish_reason"]
                    content = choice.get("delta", {}).get("content")
                    if content:
                        ids = choice.get("token_ids")
                        rec["chunks"].append({"at_us": seen, "text": content,
                                              "token_ids": ids})
                        if stream_id:
                            rec["chunks"][-1]["end_byte"] = body_bytes
            if rec["done"] and rec.get("finish_reason") in ("length", "stop") and rec["chunks"]:
                rec["status"] = "success"
    except (aiohttp.ClientError, ValueError, UnicodeError, asyncio.TimeoutError, OSError) as error:
        rec.update(status="failure", error=f"{type(error).__name__}: {error}")
    except asyncio.CancelledError:
        if rec["status"] != "timeout":
            raise
        rec["error"] = "configured client total timeout"
    finally:
        watchdog.cancel()
        rec["end_us"] = now()
        output.write(dump(rec) + "\n")
        output.flush()


async def run(args):
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = min(8192, hard) if hard != resource.RLIM_INFINITY else 8192
    if soft != resource.RLIM_INFINITY and soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    if not rows or len({row["request_id"] for row in rows}) != len(rows):
        raise ValueError("Empty or duplicate request manifest")
    offsets = [row["arrival_offset_us"] for row in rows]
    if min(offsets) < 0 or offsets != sorted(offsets):
        raise ValueError("Arrival offsets must be nonnegative and ordered")
    # Pre-serialize before starting the clock. Preserve the same physical input across layouts.
    sampling={"temperature":0}
    if args.workload=="formal":
        sampling["seed"]=0
    bodies = [dump(dict(model=args.model, messages=row["messages"], max_tokens=row["max_tokens"],
                        ignore_eos=row.get("ignore_eos", True), **sampling, stream=True,
                        stream_options={"include_usage": True})).encode() for row in rows]
    args.out.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve()
    protocol_dir = args.out/"protocol"
    protocol_dir.mkdir()
    protocol_hashes = {}
    for artifact in (here, here.parents[1]/"eval/score.py", here.parents[1]/"ops/clock_sync.py"):
        raw = artifact.read_bytes()
        (protocol_dir/artifact.name).write_bytes(raw)
        protocol_hashes[artifact.name] = hashlib.sha256(raw).hexdigest()
    trace = aiohttp.TraceConfig()

    async def sent(session, ctx, params):
        ctx.trace_request_ctx["send_us"] = now()

    async def created(session, ctx, params):
        ctx.trace_request_ctx["connection"] = "new"

    async def reused(session, ctx, params):
        ctx.trace_request_ctx["connection"] = "reused"

    trace.on_request_headers_sent.append(sent)
    trace.on_connection_create_start.append(created)
    trace.on_connection_reuseconn.append(reused)
    async with aiohttp.ClientSession(trace_configs=[trace], connector=aiohttp.TCPConnector(limit=0),
                                     timeout=aiohttp.ClientTimeout(total=None)) as s:
        wall_anchor = time.time_ns() // 1000
        mono_anchor = now()
        origin = mono_anchor + int(args.lead_s * 1e6)
        meta = {"origin_us": origin, "wall_anchor_us": wall_anchor, "mono_anchor_us": mono_anchor,
                "clock": args.clock, "clock_source": "CLOCK_MONOTONIC_RAW" if args.clock=="raw" else "CLOCK_MONOTONIC",
                "platform": platform.platform(),
                "nofile": {"before": soft, "hard": hard, "after": resource.getrlimit(resource.RLIMIT_NOFILE)[0]},
                "python": sys.version, "command": sys.argv, "aiohttp": aiohttp.__version__,
                "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                "protocol_sha256": protocol_hashes,
                "requests": len(rows), "endpoint": args.endpoint, "model": args.model,
                "timeout_s": args.timeout, "workload": args.workload,"sampling":sampling}
        boot_id=Path("/proc/sys/kernel/random/boot_id")
        if boot_id.is_file():
            meta["client_boot_id"]=boot_id.read_text().strip()
        (args.out / "client-meta.json").write_text(dump(meta) + "\n")
        probes=asyncio.create_task(sample_window(args,origin)) if args.window_duration_s is not None else None
        tasks = set()
        with (args.out / "client.jsonl").open("x", encoding="utf-8") as output:
            for row, body in zip(rows, bodies):
                target = origin + row["arrival_offset_us"]
                await wait_until(target)
                task = asyncio.create_task(request(s, args.endpoint, row, body, origin, output, args.timeout))
                tasks.add(task)
                # Observe completed task errors, avoid retaining responses throughout long runs.
                ready = {t for t in tasks if t.done()}
                for complete in ready:
                    complete.result()
                tasks.difference_update(ready)
            await asyncio.gather(*tasks)
        if probes:
            await probes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--endpoint", default="http://127.0.0.1:18000/v1/chat/completions")
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workload", choices=["mock", "smoke", "development", "diagnostic", "validation", "formal", "quality"], required=True)
    p.add_argument("--lead-s", type=float, default=1)
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--clock", choices=["raw","mono"], default="mono")
    p.add_argument("--window-start-s",type=float,default=0)
    p.add_argument("--window-duration-s",type=float)
    args = p.parse_args()
    CLOCK = time.CLOCK_MONOTONIC_RAW if args.clock=="raw" else time.CLOCK_MONOTONIC
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        p.error("timeout must be positive and finite")
    asyncio.run(run(args))
