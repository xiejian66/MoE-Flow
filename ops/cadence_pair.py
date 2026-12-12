"""Paired synthetic SSE calibration. Collector runs under WSL, scorer is offline."""
import argparse
import asyncio
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TUNNEL = "http://127.0.0.1:18000"
ENDPOINT = "/calibration/transport"
PLAN = [(rep, n, side) for rep in (1,2) for n in (1,8,64)
        for side in (("local","tunnel") if rep==1 else ("tunnel","local"))]


def now():
    if hasattr(time,"CLOCK_MONOTONIC_RAW"):
        return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)//1000
    return time.monotonic_ns()//1000


async def local_server(ready):
    from aiohttp import web

    # Mirror gateway/serve.py::transport_probe. Only this endpoint is registered.
    async def probe(req):
        stream = web.StreamResponse(headers={"Content-Type":"text/event-stream"})
        await stream.prepare(req)
        target = asyncio.get_running_loop().time()
        for index in range(100):
            target += .025
            await asyncio.sleep(max(0,target-asyncio.get_running_loop().time()))
            data = json.dumps(dict(index=index, emitted_us=time.monotonic_ns()//1000))
            await stream.write(("data: "+data+"\n\n").encode())
        await stream.write_eof()
        return stream

    app = web.Application()
    app.router.add_get(ENDPOINT,probe)
    runner = web.AppRunner(app,access_log=None)
    await runner.setup()
    await web.TCPSite(runner,"127.0.0.1",0).start()
    ready.send((os.getpid(),runner.addresses[0][1]))
    try:
        while not ready.poll():
            await asyncio.sleep(.2)
    finally:
        await runner.cleanup()


def child(pipe):
    asyncio.run(local_server(pipe))


@contextmanager
def loopback():
    ctx = mp.get_context("spawn")
    parent,remote = ctx.Pipe()
    process = ctx.Process(target=child,args=(remote,),daemon=True)
    process.start()
    remote.close()
    try:
        if not parent.poll(10):
            raise TimeoutError("Local calibration process did not start")
        pid,port = parent.recv()
        if pid==os.getpid() or port==18000:
            raise RuntimeError("Invalid local calibration endpoint")
        yield f"http://127.0.0.1:{port}",pid
    finally:
        parent.close()
        process.join(2)
        if process.is_alive():
            process.terminate()
            process.join()
        process.close()


async def receive(client,url,stream_id,barrier):
    await barrier.wait()
    events = []
    rec = dict(stream=stream_id,start_us=now(),events=events,status="error")
    try:
        async with client.get(url+ENDPOINT,allow_redirects=False) as resp:
            rec.update(http_status=resp.status,headers_us=now())
            if resp.status!=200 or resp.content_type!="text/event-stream":
                raise ValueError(f"HTTP {resp.status}, content type {resp.content_type}")
            async for data in resp.content:
                if not data.startswith(b"data:"):
                    continue
                if await resp.content.readline() not in (b"\n",b"\r\n"):
                    raise ValueError("Expected a one-line SSE event")
                seen = now()
                item = json.loads(data[5:])
                if item["index"]!=len(events) or not isinstance(item["emitted_us"],int):
                    raise ValueError(f"Unexpected event at position {len(events)}")
                if events and item["emitted_us"]<events[-1]["emitted_us"]:
                    raise ValueError("Emission time went backwards")
                events.append(dict(index=item["index"],emitted_us=item["emitted_us"],received_us=seen))
        if len(events)!=100:
            raise ValueError(f"Expected 100 events, received {len(events)}")
        rec["status"]="ok"
    except Exception as exc:
        rec["error"]=f"{type(exc).__name__}: {exc}"
    rec["end_us"]=now()
    return rec


async def wave(url,n,timeout):
    import aiohttp
    # Cold, independent HTTP connections on both sides. The SSH tunnel stays up.
    barrier = asyncio.Event()
    async with aiohttp.ClientSession(trust_env=False,connector=aiohttp.TCPConnector(limit=n,force_close=True),
                                     timeout=aiohttp.ClientTimeout(total=timeout,ceil_threshold=timeout+1)) as client:
        tasks = [asyncio.create_task(receive(client,url,i,barrier)) for i in range(n)]
        await asyncio.sleep(0)
        barrier.set()
        return await asyncio.gather(*tasks)


async def check_idle(path,position):
    import aiohttp
    record = dict(position=position,start_us=now(),idle=False)
    try:
        async with aiohttp.ClientSession(trust_env=False,timeout=aiohttp.ClientTimeout(total=6)) as client:
            async with client.get(TUNNEL+"/state",allow_redirects=False) as response:
                response.raise_for_status()
                state = record["state"] = await response.json()
                reps = state["replicas"]
                record["idle"] = bool(reps) and all(r["pending_requests"]==r["active"]==0 and
                    0<=state["server_us"]-r["sample_us"]<=2_000_000 and
                    r["metrics"].get("num_requests_running")==r["metrics"].get("num_requests_waiting")==0
                    for r in reps)
    except Exception as exc:
        record["error"]=f"{type(exc).__name__}: {exc}"
    with path.open("a",encoding="utf8") as f:
        print(json.dumps(dict(record,end_us=now())),file=f)
    if not record["idle"]:
        raise RuntimeError(f"Gateway idle check failed at {position}, see {path}")


def p95(values):
    values = sorted(x for x in values if x is not None)
    return values[math.ceil(.95*len(values))-1] if values else None


def stream_stats(row):
    events = row["events"]
    ok = row["status"]=="ok"
    if ok and [x["index"] for x in events]!=list(range(100)):
        raise ValueError("Incomplete or reordered success record")
    out = {key:row.get(key) for key in ("wave","rep","n","side","stream","status","http_status","error")}
    out.update(events=len(events),first_us=events[0]["received_us"]-row["start_us"] if events else None)
    gaps = {}
    for side,field in (("server","emitted_us"),("wsl","received_us")):
        v = [b[field]-a[field] for a,b in zip(events,events[1:])]
        if any(x<0 for x in v):
            raise ValueError("Clock went backwards")
        gaps[side] = v
        out.update({side+"_p95_us":p95(v),side+"_max_us":max(v,default=None),
                    side+"_gt100ms":sum(x>100000 for x in v),side+"_lt1ms":sum(x<1000 for x in v)})
    out["wsl_only_gt100ms"]=sum(a<=100000<b for a,b in zip(gaps["server"],gaps["wsl"]))
    return out


def aggregate(number,rep,n,side,raw):
    if [r["stream"] for r in raw]!=list(range(n)) or any(
            (r["wave"],r["rep"],r["n"],r["side"])!=(number,rep,n,side) for r in raw):
        raise ValueError(f"Invalid membership of wave {number}")
    streams = [stream_stats(r) for r in raw]
    good = [x for x in streams if x["status"]=="ok"]
    summary = dict(wave=number,rep=rep,n=n,side=side,ok=len(good),errors=n-len(good),
                   start_spread_us=max(r["start_us"] for r in raw)-min(r["start_us"] for r in raw),
                   first_p95_us=p95(s["first_us"] for s in good),gaps=99*len(good))
    for prefix,field in (("server","emitted_us"),("wsl","received_us")):
        summary[prefix+"_p95_of_p95_us"] = p95(s[prefix+"_p95_us"] for s in good)
        for suffix in ("_gt100ms","_lt1ms"):
            summary[prefix+suffix] = sum(s[prefix+suffix] for s in good)
        # A fanout target does not prove simultaneous live streams.
        edges = [(r["events"][i][field],delta) for r in raw if r["status"]=="ok" for i,delta in ((0,1),(-1,-1))]
        live = peak = 0
        for _,delta in sorted(edges):
            live += delta
            peak = max(peak,live)
        summary[prefix+"_peak_overlapping"] = peak
    summary["wsl_only_gt100ms"]=sum(s["wsl_only_gt100ms"] for s in good)
    return streams,summary


def recompute(out):
    raw = [json.loads(x) for x in (out/"streams.jsonl").read_bytes().splitlines() if x.strip()]
    results,details = [],[]
    pos = 0
    for number,(rep,n,side) in enumerate(PLAN,1):
        if pos==len(raw):
            break
        records,summary = aggregate(number,rep,n,side,raw[pos:pos+n])
        pos += n
        details.extend(records)
        results.append(summary)
    if pos!=len(raw):
        raise ValueError("Unexpected records beyond the 12 planned waves")
    if not results:
        return False
    for name,rows in (("per-stream",details),("summary",results)):
        with (out/(name+".csv")).open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    ok = sum(x["ok"] for x in results)
    def ms(v):
        return "—" if v is None else f"{v/1000:.3f}"
    lines = ["# WSL 本机与 SSH 隧道的 SSE 节奏对照","",
             f"完成 {len(results)}/12 波，{ok}/{len(details)} 条已发起流收到完整 100 个事件。每个事件目标间隔为 25 ms。"
             "本机端点由独立进程运行，隧道端点为现有网关的合成校准流。两侧每波都新建 HTTP 连接，不调用模型。","",
             "| 轮 | 目标流数 | 路径 | 成功 | WSL 峰值重叠 | 首块 P95 ms | 发出间隔 ms | 收到间隔 ms | 发出 / 收到 >100 ms | 发出 / 收到 <1 ms |",
             "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        side = "本机" if r["side"]=="local" else "隧道"
        lines.append(f"| {r['rep']} | {r['n']} | {side} | {r['ok']}/{r['n']} | {r['wsl_peak_overlapping']} | "
                     f"{ms(r['first_p95_us'])} | {ms(r['server_p95_of_p95_us'])} | {ms(r['wsl_p95_of_p95_us'])} | "
                     f"{r['server_gt100ms']} / {r['wsl_gt100ms']} | {r['server_lt1ms']} / {r['wsl_lt1ms']} |")
    lines += ["","间隔列按每条成功流的 99 个间隔取 P95，再在同波流间取 P95，均用最近秩。阈值列为成功流的间隔次数。"
              "峰值重叠按首次至末次可见事件区间计算。首块从 WSL 发起 GET 前到首个完整 SSE 事件，包含建连与首次等待。",
              "同流同序号对齐发出和接收，分别在各自主机的单调时钟上做差。路径差异可能包含服务端排程、SSH、网络和客户端处理。"
              "这些数据无法单独估计网络单向时延，也不能代替模型推理的达标率。",
              "逐流结果与失败详见 [per-stream.csv](per-stream.csv)，原始事件见 [streams.jsonl](streams.jsonl)。"
              "在项目根目录运行 `python -B ops/cadence_pair.py --recompute runs/目录名` 离线复算。"]
    (out/"evidence.md").write_text("\n".join(lines).replace("runs/目录名","runs/"+out.name)+"\n",encoding="utf8")
    return len(results)==len(PLAN) and ok==len(details)


async def collect(out,timeout):
    import aiohttp
    await check_idle(out/"state.jsonl","before")
    with loopback() as (local,pid), (out/"streams.jsonl").open("x",encoding="utf8") as f:
        meta = dict(plan=PLAN,local=local,tunnel=TUNNEL,endpoint=ENDPOINT,timeout_s=timeout,
                    local_server_pid=pid,client_pid=os.getpid(),platform=platform.platform(),python=sys.version,
                    aiohttp=aiohttp.__version__,client_clock="CLOCK_MONOTONIC_RAW",start_epoch_ns=time.time_ns(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        (out/"meta.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")
        for number,(rep,n,side) in enumerate(PLAN,1):
            records = await wave(local if side=="local" else TUNNEL,n,timeout)
            for r in records:
                print(json.dumps(dict(wave=number,rep=rep,n=n,side=side,**r),separators=(",",":")),file=f)
            f.flush()
            print(f"wave {number}/12 {side} {sum(r['status']=='ok' for r in records)}/{n}",flush=True)
    await check_idle(out/"state.jsonl","after")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path,nargs="?")
    p.add_argument("--timeout",type=float,default=20)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--recompute",action="store_true")
    mode.add_argument("--self-test",action="store_true",help="One local stream only, no tunnel, no files")
    a = p.parse_args()
    if a.self_test:
        with loopback() as (url,pid):
            sample, = asyncio.run(wave(url,1,6))
            if sample["status"]!="ok":
                raise RuntimeError(sample.get("error"))
            print(json.dumps(stream_stats(sample)))
        return True
    if not a.out:
        p.error("Specify a new run directory under runs/")
    out = a.out.resolve()
    if a.recompute:
        return recompute(out)
    if not sys.platform.startswith("linux") or "microsoft" not in platform.release().lower():
        p.error("Run collection from WSL")
    if out.parent!=(ROOT/"runs").resolve() or not math.isfinite(a.timeout) or a.timeout<=0:
        p.error("Expected a direct child of runs/ and a positive timeout")
    import fcntl
    with (ROOT/"runs/.client-queue.lock").open("a") as queue, (ROOT/"runs/.network-io.lock").open("a") as lock:
        fcntl.flock(queue,fcntl.LOCK_EX)
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (ROOT/"runs/.timing-active").exists():
            raise RuntimeError("Another timing run is marked active")
        out.mkdir(exist_ok=False)
        try:
            asyncio.run(collect(out,a.timeout))
        finally:
            if (out/"streams.jsonl").is_file():
                success = recompute(out)
    return success


if __name__=="__main__":
    raise SystemExit(0 if main() else 1)
