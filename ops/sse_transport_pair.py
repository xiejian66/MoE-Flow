"""Explicit WSL ABBA probe of two private SSH tunnels, plus offline scoring."""
import argparse
import asyncio
import base64
import csv
import hashlib
import json
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

import aiohttp

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
sys.path.insert(0, str(ROOT))
from gateway.serve import calibration_chat_event
from ops.cadence_pair import ENDPOINT, aggregate, now

PLAN = ("plain", "compressed", "compressed", "plain")
N, COUNT, TIMEOUT = 64, 100, 20
TARGET = "127.0.0.1:8000"


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def negotiation(log, side, port):
    # Accept actual key exchange in both directions, not the requested flag alone.
    methods = dict(re.findall(r"kex: (server->client|client->server) [^\n]*?compression: (\S+)", log))
    allowed = {"none"} if side == "plain" else {"zlib", "zlib@openssh.com"}
    if any(value not in allowed for value in methods.values()):
        raise RuntimeError(f"Unexpected {side} SSH compression: {methods}")
    if len(methods) == 2 and f"Local forwarding listening on 127.0.0.1 port {port}." in log:
        return methods


@asynccontextmanager
async def tunnel(out, side, route=None):
    if route is None:
        choice=RUNS/"WSL-route-01/choice.json"
        route=json.loads(choice.read_bytes())["route"] if choice.is_file() else "socks"
    if route not in ("socks","direct"):
        raise ValueError("unknown WSL route")
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    if port in (18000, 8000):
        raise RuntimeError("Reserved project port")
    mode = ["-C"] if side == "compressed" else ["-o", "Compression=no"]
    switch=["--direct-project-route"] if route=="direct" else []
    cmd = ["bash", "ops/remote.sh", "--tunnel", *switch, "-v", *mode, "-L", f"127.0.0.1:{port}:{TARGET}"]
    info = dict(side=side, port=port, command=cmd, route=route, start_epoch_ns=time.time_ns())
    # remote.sh --tunnel execs ssh with ControlMaster=no, ControlPath=none and ExitOnForwardFailure.
    # Keep potentially identifying debug lines off the evidence disk.
    with tempfile.TemporaryFile() as trace:
        proc = subprocess.Popen(cmd, cwd=ROOT, start_new_session=True, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=trace)
        info["pid"] = proc.pid
        try:
            deadline = time.monotonic() + 60
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"{side} SSH exited during setup: {proc.returncode}")
                methods = negotiation(os.pread(trace.fileno(), 131072, 0).decode(errors="replace"), side, port)
                if methods:
                    info.update(negotiated=methods, ready_epoch_ns=time.time_ns())
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{side} SSH setup")
                await asyncio.sleep(.1)
            yield proc, f"http://127.0.0.1:{port}"
        finally:
            info["exit_before_cleanup"] = proc.poll()
            if proc.returncode is None:
                # Kill only this new session's private ssh and ProxyCommand child.
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            info.update(returncode=proc.wait(), end_epoch_ns=time.time_ns())
            trace.seek(0)
            log = trace.read().decode(errors="replace")
            info["used_proxy_command"]="Executing proxy command:" in log
            info["route_verified"]=(f"Project SSH route={route}" in log and
                                    info["used_proxy_command"]==(route=="socks") and "ready_epoch_ns" in info)
            info["observations"] = [line for line in log.splitlines() if re.search(
                r"kex: (?:server|client)->|Enabling compression|compress (?:incoming|outgoing):|^Transferred:|"
                r"Local forwarding listening on 127\.0\.0\.1 |[Bb]roken pipe|Connection reset|"
                r"Too many open files|open failed:|Connection timed out|Address already in use", line)]
            save(out / f"ssh-{side}.json", info)


async def receive(client, url, stream, ready):
    await ready.wait()
    frames = []
    row = dict(stream=stream, start_us=now(), frames=frames, timeout=False)
    try:
        async with client.get(url + ENDPOINT, params=dict(profile="chat400", stream=str(stream)),
                              allow_redirects=False) as response:
            row.update(http_status=response.status, headers_us=now(), content_type=response.content_type)
            if response.status != 200 or response.content_type != "text/event-stream":
                raise ValueError(f"HTTP {response.status}, type {response.content_type}")
            async for data in response.content:
                end = await response.content.readline()
                frames.append((now(), data + end))
                if end != b"\n" or len(frames) > COUNT:
                    raise ValueError("Malformed or extra SSE frame")
        row["eof"] = True
    except Exception as exc:
        row.update(timeout=isinstance(exc, asyncio.TimeoutError), error=f"{type(exc).__name__}: {exc}")
    row["end_us"] = now()
    return row


async def wave(url, n=N, timeout=TIMEOUT):
    # Keep JSON parsing, content verification and base64 encoding outside the timed fanout.
    ready = asyncio.Event()
    async with aiohttp.ClientSession(trust_env=False, connector=aiohttp.TCPConnector(limit=n, force_close=True),
            timeout=aiohttp.ClientTimeout(total=timeout, ceil_threshold=timeout + 1)) as client:
        tasks = [asyncio.create_task(receive(client, url, i, ready)) for i in range(n)]
        await asyncio.sleep(0)
        ready.set()
        rows = await asyncio.gather(*tasks)
    for row in rows:
        row["frames"] = [(t, base64.b64encode(data).decode("ascii")) for t, data in row["frames"]]
    return rows


def validate(row):
    events, sizes = [], []
    problem = row.get("error")
    try:
        for i, (seen, encoded) in enumerate(row["frames"]):
            wire = base64.b64decode(encoded, validate=True)
            stamp = json.loads(wire[6:])["emitted_us"]
            if i >= COUNT or type(stamp) is not int or wire != calibration_chat_event(row["stream"], i, stamp):
                raise ValueError(f"Unexpected frame at index {i}")
            if not row["start_us"] <= seen <= row["end_us"] or (events and
                    (stamp < events[-1]["emitted_us"] or seen < events[-1]["received_us"])):
                raise ValueError(f"Invalid clock at index {i}")
            events.append(dict(index=i, emitted_us=stamp, received_us=seen))
            sizes.append(len(wire))
        if (not row.get("eof") or len(events) != COUNT or row.get("http_status") != 200 or
                row.get("content_type") != "text/event-stream" or row["timeout"]):
            raise ValueError(f"Incomplete response, {len(events)} verified frames")
    except (ValueError, TypeError, KeyError) as exc:
        problem = problem or str(exc)
    return dict(row, status="error" if problem else "ok", events=events, error=problem, sizes=sizes)


def score_wave(number, raw, n=N):
    rows = [validate(row) for row in raw]
    details, stats = aggregate(number, (number + 1) // 2, n, PLAN[number - 1], rows)
    for d, row in zip(details, rows):
        d.update(timeout=row["timeout"], frames=len(row["frames"]), verified_bytes=sum(row["sizes"]))
    sizes = [size for row in rows for size in row["sizes"]]
    stats.update(timeouts=sum(r["timeout"] for r in rows), frames=sum(len(r["frames"]) for r in rows),
                 verified=len(sizes), verified_bytes=sum(sizes), min_bytes=min(sizes, default=None),
                 max_bytes=max(sizes, default=None))
    return details, stats


def recompute(out, n=N):
    rows, streams, waves = [], [], []
    with (out / "streams.jsonl").open(encoding="utf8") as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) == n:
                details, stats = score_wave(len(waves) + 1, rows, n)
                streams.extend(details)
                waves.append(stats)
                rows.clear()
    if rows or not waves:
        raise ValueError("Expected whole waves in streams.jsonl")
    pairs = []
    for i in range(0, len(waves) - 1, 2):
        a, b = sorted(waves[i:i+2], key=lambda x: x["side"] != "plain")
        full = a["ok"] == b["ok"] == n
        delta = dict(rep=a["rep"], plain=a["wave"], compressed=b["wave"], all_ok=full)
        for k in ("ok", "timeouts", "first_p95_us", "server_p95_of_p95_us", "wsl_p95_of_p95_us",
                  "server_gt100ms", "wsl_gt100ms", "wsl_only_gt100ms"):
            delta["delta_" + k] = b[k] - a[k] if full or k in ("ok", "timeouts") else None
        pairs.append(delta)
    for filename, items in (("per-stream", streams), ("summary", waves), ("delta", pairs)):
        if items:
            with (out / (filename + ".csv")).open("w", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(items[0]))
                writer.writeheader()
                writer.writerows(items)
    def ms(x):
        return "—" if x is None else f"{x / 1000:.3f}"
    lines = ["# WSL 合成中文流的 SSH 压缩对照", "",
             f"已归档 {len(waves)}/4 波，目标每波 {n} 流，每流 100 事件，目标间隔 25 ms。A 普通，B 压缩。"
             "校验数包括失败流的有效前缀，间隔与首块只计完整流。", "",
             "| 波 | 路径 | 完整 / 超时 | 校验事件 | 每事件 B | 网关 / WSL 峰值重叠 | 首块 P95 ms | 网关 / WSL 间隔 ms | 网关 / WSL >100 ms | 仅 WSL >100 ms |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for w in waves:
        size = f"{w['min_bytes']}–{w['max_bytes']}" if w['verified'] else "—"
        lines.append(f"| {w['wave']} | {w['side']} | {w['ok']} / {w['timeouts']} | {w['verified']} | "
                     f"{size} | {w['server_peak_overlapping']} / {w['wsl_peak_overlapping']} | "
                     f"{ms(w['first_p95_us'])} | {ms(w['server_p95_of_p95_us'])} / {ms(w['wsl_p95_of_p95_us'])} | "
                     f"{w['server_gt100ms']} / {w['wsl_gt100ms']} | {w['wsl_only_gt100ms']} |")
    lines += ["", "间隔先按流取 P95 再按波取 P95。仅 WSL 超限按同流同序号两端间隔配对。"
              "首块包含 HTTP 建连与首个发送周期。每对压缩减普通见 delta.csv，有缺流时只比较完整数及超时数。"
              "请结合 state.jsonl、两份 ssh-*.json 与 run.json 判断前后空载、协商和异常退出。"
              "合成流不调用模型，不能据此认定原断链原因或改写正式成绩。"]
    (out / "evidence.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return len(waves) == 4 and all(w["ok"] == n for w in waves)


async def idle(out, side, link, position):
    proc, url = link
    check = dict(side=side, position=position, idle=False, start_us=now())
    try:
        if proc.poll() is not None:
            raise RuntimeError(f"{side} SSH exited: {proc.returncode}")
        async with aiohttp.ClientSession(trust_env=False, timeout=aiohttp.ClientTimeout(total=6)) as client:
            async with client.get(url + "/state", allow_redirects=False) as response:
                response.raise_for_status()
                s = check["state"] = await response.json()
                check["idle"] = bool(s["replicas"]) and all(
                    r["pending_requests"] == r["active"] == 0 and 0 <= s["server_us"] - r["sample_us"] <= 2_000_000
                    and r["metrics"].get("num_requests_running") == r["metrics"].get("num_requests_waiting") == 0
                    for r in s["replicas"])
    except Exception as exc:
        check["error"] = repr(exc)
    with (out / "state.jsonl").open("a", encoding="utf8") as f:
        print(json.dumps(dict(check, end_us=now())), file=f)
    return check["idle"]


async def collect(out):
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        loop.add_signal_handler(sig, task.cancel)
    async with tunnel(out, "plain") as a, tunnel(out, "compressed") as b:
        links = {"plain": a, "compressed": b}
        if not all([await idle(out, side, link, "before") for side, link in links.items()]):
            raise RuntimeError("Gateway not idle or tunnel unavailable, see state.jsonl")
        with (out / "streams.jsonl").open("x", encoding="utf8") as f:
            for number, side in enumerate(PLAN, 1):
                proc, url = links[side]
                if proc.poll() is not None:
                    raise RuntimeError(f"{side} SSH exited before wave {number}: {proc.returncode}")
                rows = await wave(url)
                for row in rows:
                    row.update(wave=number, side=side, n=N, rep=(number + 1) // 2)
                    print(json.dumps(row, separators=(",", ":")), file=f)
                f.flush()
                _, stats = score_wave(number, rows)
                print(json.dumps(stats), flush=True)
                if number < len(PLAN):
                    await asyncio.sleep(.5)
        if not all([await idle(out, side, link, "after") for side, link in links.items()]):
            raise RuntimeError("Gateway or tunnel failed final check, see state.jsonl")


def run(out):
    import fcntl
    marker = RUNS / ".timing-active"
    with (RUNS / ".client-queue.lock").open("a") as queue, (RUNS / ".network-io.lock").open("a") as lock:
        for f in (queue, lock):
            fcntl.flock(f, fcntl.LOCK_EX)
        if marker.exists():
            raise RuntimeError("Another timing run is marked active")
        out.mkdir(exist_ok=False)
        meta = dict(plan=PLAN, streams=N, events=COUNT, period_ms=25, timeout_s=TIMEOUT, endpoint=ENDPOINT,
                    profile="chat400", python=sys.version, aiohttp=aiohttp.__version__, platform=platform.platform(),
                    start_epoch_ns=time.time_ns(), client_clock="CLOCK_MONOTONIC_RAW", complete=False,
                    sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in
                            ("ops/sse_transport_pair.py", "ops/remote.sh", "ops/cadence_pair.py", "gateway/serve.py")})
        save(out / "run.json", meta)
        ok = False
        with marker.open("x", encoding="utf8") as m:
            print(out, file=m)
        try:
            asyncio.run(collect(out))
            meta["complete"] = all(json.loads((out / f"ssh-{s}.json").read_bytes())["exit_before_cleanup"] is None
                                   for s in set(PLAN))
        except BaseException as exc:
            meta["failure"] = repr(exc)
            raise
        finally:
            if marker.exists() and marker.read_text(encoding="utf8").strip() == str(out):
                marker.unlink()
            meta["end_epoch_ns"] = time.time_ns()
            save(out / "run.json", meta)
            if (out / "streams.jsonl").is_file() and (out / "streams.jsonl").stat().st_size:
                ok = recompute(out)
        return meta["complete"] and ok


async def self_test():
    # Extract only the target handler. Never start the gateway's replica scrapers or SSH.
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from gateway.serve import make_app
    src = make_app(argparse.Namespace(replica=[], calibration=None, policy="static"))
    handler = next(r.handler for r in src.router.routes() if r.method == "GET" and r.resource.canonical == ENDPOINT)
    app = web.Application()
    app.router.add_get(ENDPOINT, handler)
    async with TestServer(app, host="127.0.0.1", handler_cancellation=True) as server:
        url = str(server.make_url("/")).rstrip("/")
        rows = await wave(url, 2, 8)
        partial, = await wave(url, 1, .15)
    assert partial["timeout"] and validate(partial)["status"] == "error"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        with (out / "streams.jsonl").open("w", encoding="utf8") as f:
            for number, side in enumerate(PLAN, 1):
                for row in rows:
                    row.update(wave=number, n=2, side=side, rep=(number+1)//2)
                    print(json.dumps(row), file=f)
        assert recompute(out, 2)
        with (out / "delta.csv").open(encoding="utf8") as f:
            assert [r["delta_wsl_gt100ms"] for r in csv.DictReader(f)] == ["0", "0"]
    frames = rows[0]["frames"]
    for bad in (frames[:-1], frames + frames[:1], frames[1:] + frames[:1], rows[1]["frames"]):
        assert validate(dict(rows[0], frames=bad))["status"] == "error"
    fake = [(i*25_000 + (100_000 if i == COUNT-1 else 0),
             base64.b64encode(calibration_chat_event(0, i, 123456789012+i*25_000))) for i in range(COUNT)]
    sample = dict(rows[0], wave=1, rep=1, n=1, side="plain", frames=fake, start_us=0, end_us=3_000_000)
    _, stats = score_wave(1, [sample], 1)
    assert stats["wsl_only_gt100ms"] == 1 and stats["server_gt100ms"] == 0
    for side, method in (("plain", "none"), ("compressed", "zlib@openssh.com")):
        log = "".join(f"debug1: kex: {d} cipher: test compression: {method}\n"
                      for d in ("server->client", "client->server"))
        assert not negotiation(log, side, 12345)
        log += "debug1: Local forwarding listening on 127.0.0.1 port 12345."
        assert negotiation(log, side, 12345)
        try:
            negotiation(log.replace(method, "unexpected", 1), side, 12345)
        except RuntimeError:
            continue
        raise AssertionError("Accepted a compression mismatch")
    print(f"Local handler 2 x 100 OK, timeout after {len(partial['frames'])} frames, "
          f"{stats['min_bytes']}–{stats['max_bytes']} B, mock ABBA and negative checks OK. No SSH.")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path, help="Explicitly start two private SSH tunnels on WSL")
    mode.add_argument("--recompute", type=Path, help="Offline, read stored streams only")
    mode.add_argument("--self-test", action="store_true", help="Only a temporary loopback mock")
    args = p.parse_args()
    if args.self_test:
        return asyncio.run(self_test())
    if args.recompute:
        return recompute(args.recompute.resolve())
    if not sys.platform.startswith("linux") or "microsoft" not in platform.release().lower():
        p.error("Collection requires WSL")
    out = args.run.resolve()
    if out.parent != RUNS.resolve() or out.exists():
        p.error("Specify a fresh directory directly under runs/")
    return run(out)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
