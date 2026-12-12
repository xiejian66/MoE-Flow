"""Select one WSL-to-project SSH route using registered synthetic SSE waves only."""
import argparse
import asyncio
import fcntl
import hashlib
import json
from evidence_io import publish
from sse_transport_pair import COUNT, N, RUNS, TIMEOUT, aggregate, idle, tunnel, validate, wave

ORDER=["socks","direct","direct","socks"]
PROTOCOL=RUNS/"WSL-route-protocol/registration.json"
DIRECTORY=RUNS/"WSL-route-01"


def load(path):
    return json.loads(path.read_bytes())


def record(path, value):
    publish(path,(json.dumps(value,indent=2,sort_keys=True)+"\n").encode())


def protocol():
    p=load(PROTOCOL)
    if (p["order"]!=ORDER or p["pairs"]!=[[1,2],[4,3]] or p["streams"]!=N or p["events"]!=COUNT
            or p["period_ms"]!=25 or p["timeout_s"]!=TIMEOUT):
        raise ValueError("unexpected WSL route calibration")
    return p


def decide(rows):
    if len(rows)!=4 or any((r.get("wave"),r.get("side"))!=(i,side)
                          or not r.get("negotiated") or not r.get("idle")
                          or r.get("n")!=N or not isinstance(r.get("ok"),int)
                          or not 0<=r["ok"]<=N for i,(r,side) in enumerate(zip(rows,ORDER),1)):
        return "socks","missing or invalid measurement"
    def rank(r):
        if r["ok"]==0:
            return (0,)
        return (r["ok"],-r["wsl_only_gt100ms"],-r["wsl_p95_of_p95_us"],-r["first_p95_us"])
    for old,new in ((0,1),(3,2)):
        candidate=rows[new]
        if candidate["ok"]!=N or candidate.get("verified")!=N*COUNT or not candidate.get("survived"):
            return "socks","direct wave incomplete"
        if rank(candidate)<=rank(rows[old]):
            return "socks","no consistent direct improvement"
    return "direct","both adjacent comparisons favor direct"


def analyze(directory):
    protocol()
    result=[]
    for number,route in enumerate(ORDER,1):
        folder=directory/f"wave-{number}"
        data=folder/"streams.jsonl"
        link=folder/"ssh-plain.json"
        states=folder/"state.jsonl"
        if not data.exists() or not link.exists() or not states.exists():
            result.append(dict(wave=number,side=route,measurement_missing=True))
            continue
        ssh=load(link)
        state=json.loads(states.read_bytes().splitlines()[0])
        rows=[validate(json.loads(x)) for x in data.read_bytes().splitlines()]
        _,item=aggregate(number,(number+1)//2,N,route,rows)
        item.update(verified=sum(len(row["events"]) for row in rows),
                    idle=bool(state.get("idle")) and state.get("position")=="before",
                    survived="exit_before_cleanup" in ssh and ssh["exit_before_cleanup"] is None,
                    negotiated=(ssh.get("route")==route and ssh.get("route_verified") is True
                                and ssh.get("negotiated")=={"server->client":"none","client->server":"none"}))
        result.append(item)
    return result


def choice(rows):
    route,reason=decide(rows)
    return dict(route=route,reason=reason,protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
                summary_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())


async def collect(directory):
    for number,route in enumerate(ORDER,1):
        folder=directory/f"wave-{number}"
        folder.mkdir()
        try:
            async with tunnel(folder,"plain",route) as link:
                if not await idle(folder,route,link,"before"):
                    continue
                rows=await wave(link[1])
                for row in rows:
                    row.update(wave=number,rep=(number+1)//2,n=N,side=route)
                publish(folder/"streams.jsonl",b"".join((json.dumps(r)+"\n").encode() for r in rows))
        except (OSError,RuntimeError,TimeoutError) as exc:
            record(folder/"failure.json",dict(error=type(exc).__name__))


def run():
    protocol()
    with (RUNS/".client-queue.lock").open("a") as client,(RUNS/".network-io.lock").open("a") as lock:
        for file in (client,lock):
            fcntl.flock(file,fcntl.LOCK_EX)
        gate=RUNS/".timing-active"
        if gate.exists() or (RUNS/"frozen-01/selection.json").exists():
            raise RuntimeError("wait for an idle development service")
        if not DIRECTORY.exists():
            DIRECTORY.mkdir()
            with gate.open("x") as f:
                print(DIRECTORY,file=f)
            try:
                asyncio.run(collect(DIRECTORY))
            finally:
                if gate.exists() and gate.read_text().strip()==str(DIRECTORY):
                    gate.unlink()
        rows=analyze(DIRECTORY)
        record(DIRECTORY/"summary.json",rows)
        record(DIRECTORY/"choice.json",choice(rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",action="store_true")
    if cli.parse_args().run:
        run()
    rows=analyze(DIRECTORY)
    result=choice(rows)
    if load(DIRECTORY/"summary.json")!=rows or load(DIRECTORY/"choice.json")!=result:
        raise ValueError("saved route decision disagrees with the SSE observations")
    print(json.dumps(result),flush=True)
