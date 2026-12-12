"""WSL-only arrival-control diagnostic for static and backlog routing. No SLO scores."""
import argparse
import asyncio
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import aiohttp

from layout import GATE, ROOT, launch, remote, stop, verify_live
from paired_rounds import snapshot_tunnel, until_free
from switch_gateway import switch

sys.path.insert(0, str(ROOT/'client'))
import replay
from drain import observe


RUNS = ROOT/'runs'
INPUT = RUNS/'validation-input-v1/mixed-96.jsonl'
ORDER = ('static', 'backlog', 'backlog', 'static')
URL = 'http://127.0.0.1:18000/v1/chat/completions'


def prepare(rows):
    bodies, plan = {}, {}
    for row in rows:
        rid = row['request_id']
        if rid in plan or not row['ignore_eos']:
            raise ValueError('expected unique fixed-length requests')
        body = replay.dump(dict(model='qwen', messages=row['messages'], max_tokens=row['max_tokens'],
                                ignore_eos=True, temperature=0, stream=True,
                                stream_options={'include_usage': True})).encode()
        bodies[rid] = body
        plan[rid] = dict(tokens=row['input_tokens'], offset_us=row['arrival_offset_us'],
                         sha256=hashlib.sha256(body).hexdigest())
    return bodies, plan


async def stage(folder, rows, bodies, endpoint=URL):
    trace = aiohttp.TraceConfig()

    async def sent(session, ctx, params):
        ctx.trace_request_ctx['send_us'] = replay.now()

    trace.on_request_headers_sent.append(sent)
    async with aiohttp.ClientSession(trace_configs=[trace], connector=aiohttp.TCPConnector(limit=0),
                                     timeout=aiohttp.ClientTimeout(total=None)) as client:
        with (folder/'staged-responses.jsonl').open('x') as out:
            # All bodies travel through WSL. Only the gateway owns the release clock.
            origin = replay.now()
            await asyncio.gather(*(replay.request(client, endpoint, dict(row, arrival_offset_us=0),
                                   bodies[row['request_id']], origin, out, 240) for row in rows))


def unpaired_rate():
    """Pick up any additional B4 midpoint on the regular gateway of the S1 deployment."""
    choice = RUNS/'S2-ep6-compare-01/development-choice.json'
    if not choice.exists() or json.loads(choice.read_bytes())['chosen'] != 'S1-backlog':
        return None
    winner = json.loads((RUNS/'B4-compare-01/capacity-choice.json').read_bytes())['chosen']
    bracket = RUNS/f'{winner}-capacity-queue-01/capacity-bracket.json'
    rate = json.loads(bracket.read_bytes())['common_midpoint_to_compare']
    if rate is None:
        return None
    suffix = f"-clean-capacity-r{rate.replace('.', 'p')}-01/engine/score.json"
    expected = json.loads((RUNS/(winner+suffix)).read_bytes())['manifest_sha256']
    for prefix in ('S1-backlog', 'S1-matched'):
        score = RUNS/(prefix+suffix)
        if score.exists() and json.loads(score.read_bytes())['manifest_sha256'] == expected:
            return None
    return rate


def collect(cfg, directory, rows, bodies, plan):
    gateway = directory.name+'-gateway'
    def change(new, policy, arrivals=None):
        nonlocal gateway
        # A switch can commit on the server but fail its subsequent WSL probe.
        # Retain both IDs until the new gateway is confirmed or explicitly recovered.
        pending = directory/'pending-gateway.json'
        pending.write_text(json.dumps(dict(previous=gateway, new=new))+'\n')
        try:
            switch(argparse.Namespace(previous=gateway, new=new, policy=policy, calibration=None,
                                      replica=['main,18101,3','aux,18102,1'], diagnostic_arrivals=arrivals))
        except BaseException:
            if remote(f"if test -s {GATE}/runs/{new}/gateway.pid; then echo created; fi",
                      retry_safe=True).strip() == 'created':
                gateway = new
            raise
        gateway = new
        pending.rename(directory/f'{new}.json')
        verify_live(cfg, gateway)
    try:
        launch(cfg, directory)
        (directory/'admissions.json').write_text(json.dumps(plan,indent=2)+'\n')
        (directory/'manifest.sha256').write_text(hashlib.sha256(INPUT.read_bytes()).hexdigest()+'\n')
        for n,policy in enumerate(ORDER,1):
            new = f'{directory.name}-g{n}-{policy}'
            change(new, policy, plan)
            folder = RUNS/gateway
            with (RUNS/'.network-io.lock').open('a') as network:
                fcntl.flock(network, fcntl.LOCK_EX)
                if not observe(folder/'before.jsonl', 60):
                    raise RuntimeError('replicas not ready')
                marker = RUNS/'.timing-active'
                snapshot_tunnel(folder, 'before')
                marker.write_text(str(folder)+'\n')
                try:
                    asyncio.run(stage(folder, rows, bodies))
                    if not observe(folder/'after.jsonl', 120):
                        raise RuntimeError('gateway did not drain')
                finally:
                    marker.unlink(missing_ok=True)
                    snapshot_tunnel(folder, 'after')
        rate = unpaired_rate()
        transport = RUNS/'WSL-model-transport-01'
        if rate or not transport.exists():
            # These requests use the ordinary WSL clock and a new non-staging gateway.
            new = directory.name+'-capacity'
            change(new, 'backlog')
        if rate:
            subprocess.run([sys.executable, 'client/capacity_round.py', 'S1-matched', rate,
                            '--gateway', RUNS/gateway/'routes.jsonl', '--services',
                            RUNS/(directory.name+'-ep6'), RUNS/(directory.name+'-pp2')], cwd=ROOT, check=True)
        if not transport.exists():
            # Use the ordinary backlog gateway only after all four paced trials.
            probe = subprocess.run([sys.executable, 'ops/model_transport_pair.py', '--run', transport,
                                    '--gateway', gateway, '--services', directory.name+'-ep6',
                                    directory.name+'-pp2'], cwd=ROOT)
            print(f'Model transport crossover exit={probe.returncode}', flush=True)
    finally:
        if (directory/'layout.json').is_file():
            stop(directory, gateway)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=int, choices=range(1,100))
    args = parser.parse_args()
    run = RUNS/f'S1-paced-diagnostic-{args.trial:02d}'
    config = json.loads((RUNS/'fd-retest-protocol/S1-fd.json').read_bytes())
    config.update(run_id=run.name)
    replay.CLOCK = time.CLOCK_MONOTONIC_RAW
    requests = [json.loads(line) for line in INPUT.read_bytes().splitlines()]
    payloads, arrivals = prepare(requests)
    if len(arrivals) != 96 or run.exists() or Path.cwd() != ROOT:
        parser.error('expected a fresh diagnostic and all 96 arrivals from the project root')
    with (RUNS/'.client-queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        until_free()
        collect(config, run, requests, payloads, arrivals)
