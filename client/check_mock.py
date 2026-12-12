"""WSL loopback transport calibration and denominator regression with synthetic tokens."""
import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


async def main(a):
    a.out.mkdir(parents=True, exist_ok=False)
    seed = json.loads(a.seed.read_text().splitlines()[0])
    plan = a.out / "manifest.jsonl"
    cases = ["single", "merged", "reject", "lost"] + ["normal"] * (a.requests - 4)
    with plan.open("x") as f:
        for i, case in enumerate(cases):
            row = dict(seed, request_id=f"mock-{i}-{case}", arrival_offset_us=round(i*1e6/a.rate))
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
    server = await asyncio.create_subprocess_exec(sys.executable, str(ROOT/"client/mock_sse.py"),
                      "--port",str(a.port),"--log", str(a.out/"synthetic-tokens.jsonl"))
    async def invoke(*cmd, out=None):
        p = await asyncio.create_subprocess_exec(sys.executable,*map(str,cmd),stdout=out)
        if await p.wait():
            raise RuntimeError(cmd)
    try:
        for _ in range(100):
            if server.returncode is not None:
                raise RuntimeError("mock server failed to bind")
            try:
                reader, writer = await asyncio.open_connection("127.0.0.1", a.port)
                writer.close()
                await writer.wait_closed()
                break
            except OSError:
                await asyncio.sleep(.05)
        else:
            raise RuntimeError("mock unavailable")
        await invoke(ROOT/"client/replay.py",plan,"--out",a.out/"replay","--workload","mock",
                     "--clock","raw","--model","synthetic","--endpoint",f"http://127.0.0.1:{a.port}/v1/chat/completions")
        origin=json.loads((a.out/"replay/client-meta.json").read_text())["origin_us"]
        with (a.out/"score.json").open("x") as f:
            await invoke(ROOT/"eval/score.py",plan,a.out/"replay","--server-start-us",origin,
                         "--duration-s",a.requests/a.rate,"--tokens",a.out/"synthetic-tokens.jsonl",
                         "--lag-limit-ms",20,"--details",a.out/"request-scores.jsonl",out=f)
        score=json.loads((a.out/"score.json").read_text())
        if score["passes"] != a.requests - 3 or score["single"] != 1 or score["accepted_levels"]:
            raise RuntimeError(f"unexpected mock score: {score}")
        print(json.dumps(score,ensure_ascii=False))
    finally:
        if server.returncode is None:
            server.terminate()
        await server.wait()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=Path,required=True)
    p.add_argument("--rate",type=float,default=32)
    p.add_argument("--requests",type=int,default=128)
    p.add_argument("--port",type=int,default=18764)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.requests<4 or a.rate<=0:
        p.error("at least 4 requests and a positive rate are required")
    asyncio.run(main(a))
