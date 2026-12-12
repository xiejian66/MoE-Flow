"""Read a fixed-cadence gateway stream through the model's actual WSL SSH tunnel."""
import argparse
import asyncio
import json
import math
import time
from pathlib import Path

import aiohttp


async def probe(a):
    start = time.monotonic_ns() // 1000
    async with aiohttp.ClientSession(trust_env=False) as client:
        async with client.get("http://127.0.0.1:18000/calibration/transport") as resp:
            resp.raise_for_status()
            rows = []
            async for line in resp.content:
                seen = time.monotonic_ns() // 1000
                if line.startswith(b"data:"):
                    rows.append(dict(**json.loads(line[5:]), received_us=seen))
    assert [r["index"] for r in rows] == list(range(100))
    def stats(field):
        gaps = sorted(b[field]-a[field] for a,b in zip(rows,rows[1:]))
        return {k:gaps[math.ceil(q*len(gaps))-1] for k,q in (("p50_us",.5),("p95_us",.95),("max_us",1))}
    a.out.mkdir(parents=True, exist_ok=False)
    with (a.out/"transport.jsonl").open("w") as f:
        for r in rows:
            print(json.dumps(r),file=f)
    result = dict(source="gateway synthetic calibration", start_us=start,
                  first_visible_us=rows[0]["received_us"]-start,
                  server_gaps=stats("emitted_us"), wsl_gaps=stats("received_us"))
    (a.out/"summary.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    asyncio.run(probe(p.parse_args()))
