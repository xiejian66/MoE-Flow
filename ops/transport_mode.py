"""Apply the registered WSL transport crossover rule before the first held-out run."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs'
DIRECTORY = RUNS / 'WSL-model-transport-01'
REGISTRATION = RUNS / 'WSL-model-transport-protocol/registration.json'
UNIT = 'moe-h24-stream-20261211.service'


def decide(rounds, protocol):
    """Require two adjacent pair wins. Exclude changes in generator timing or input."""
    if [r.get('number') for r in rounds] != [1, 2, 3, 4]:
        return 'plain', 'incomplete crossover'
    n = protocol['planned']
    for row, mode in zip(rounds, protocol['mode']):
        if (row.get('mode') != mode or not row.get('negotiated') or not row.get('send_valid')
                or row.get('planned') != n or row.get('manifest_sha256') != protocol['manifest_sha256']
                or not isinstance(row.get('success'), int) or not isinstance(row.get('passes'), int)
                or not 0 <= row['passes'] <= row['success'] <= n or not row.get('drain_confirmed')):
            return 'plain', f"unverified round {row['number']}"
        if mode == 'plain' and row.get('tunnel_survived') is False:
            continue
        if (not row.get('tunnel_survived') or row['success'] != n or row.get('paired') != n
                or not row.get('matched_engine') or not isinstance(row.get('wsl_only_over_100ms'), int)):
            return 'plain', f"missing paired observations in round {row['number']}"
    for a, b in protocol['pairs']:
        plain, compressed = rounds[a - 1], rounds[b - 1]
        if not plain['tunnel_survived']:
            improved = compressed['success'] > plain['success'] and compressed['passes'] > plain['passes']
        else:
            improved = (compressed['passes'], -compressed['wsl_only_over_100ms']) > (
                plain['passes'], -plain['wsl_only_over_100ms'])
        if not improved:
            return 'plain', f'no improvement in rounds {a} and {b}'
    return 'compressed', 'improved in both adjacent comparisons'


def decision():
    route_raw=(RUNS/'WSL-route-01/choice.json').read_bytes()
    route=json.loads(route_raw)["route"]
    if route not in ("socks","direct"):
        raise ValueError("unknown SSH route")
    summary = DIRECTORY / 'summary.json'
    raw = summary.read_bytes() if summary.exists() else b''
    registration = REGISTRATION.read_bytes()
    rounds = json.loads(raw)['rounds'] if raw else []
    if any(r.get("negotiated") and r.get("route")!=route for r in rounds):
        raise ValueError("different paths in the compression comparison")
    mode, reason = decide(rounds, json.loads(registration)['development'])
    return dict(mode=mode, reason=reason, route=route, route_sha256=hashlib.sha256(route_raw).hexdigest(),
                summary_sha256=hashlib.sha256(raw).hexdigest() if raw else None,
                protocol_sha256=hashlib.sha256(registration).hexdigest())


def negotiated(invocation):
    if not invocation:
        return {}
    log = subprocess.check_output(['journalctl', '--user', '--no-pager', '-o', 'cat',
                                   '_SYSTEMD_INVOCATION_ID=' + invocation], text=True, timeout=5)
    return dict(re.findall(r'kex: (server->client|client->server) [^\n]*?compression: (\S+)', log))


def check_tunnel(mode):
    fields = subprocess.check_output(['systemctl', '--user', 'show', UNIT,
                                      '--property=MainPID,InvocationID,NRestarts,ActiveState'], text=True, timeout=5)
    state = dict(line.split('=', 1) for line in fields.splitlines())
    methods = negotiated(state['InvocationID'])
    expected = {'zlib@openssh.com', 'zlib'} if mode == 'compressed' else {'none'}
    if state['ActiveState'] != 'active' or len(methods) != 2 or not set(methods.values()) <= expected:
        raise RuntimeError(f'{mode} tunnel negotiation incomplete: {methods}')
    route=json.loads((DIRECTORY/'choice.json').read_bytes())["route"]
    args=(Path('/proc')/state["MainPID"]/'cmdline').read_bytes().split(b'\0')
    first=next((arg for arg in args if arg.startswith(b"ProxyCommand=")),None)
    if (route=="direct" and first!=b"ProxyCommand=none") or (route=="socks" and
            (not first or not first.startswith(b"ProxyCommand=nc -X 5 -x "))):
        raise RuntimeError("active SSH route does not match selection")
    return dict(state, compression=methods,route=route)


def activate(result):
    # Acquire both locks while every deployment is stopped. Retain the existing tunnel unit.
    with (RUNS/'.client-queue.lock').open('a') as client, (RUNS/'.network-io.lock').open('a') as network:
        fcntl.flock(client, fcntl.LOCK_EX)
        fcntl.flock(network, fcntl.LOCK_EX)
        if (RUNS/'.timing-active').exists() or (RUNS/'frozen-01/selection.json').exists():
            raise RuntimeError('cannot switch transport during measurement or after sealing')
        path = DIRECTORY / 'choice.json'
        if path.exists() and json.loads(path.read_bytes()) != result:
            raise ValueError('transport evidence changed on resume')
        if not path.exists():
            DIRECTORY.mkdir(exist_ok=True)
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(result, indent=2)+'\n')
            tmp.replace(path)
        subprocess.run(['systemctl', '--user', 'restart', UNIT], check=True, timeout=45)
        deadline = time.monotonic() + 90
        while True:
            try:
                actual = check_tunnel(result['mode'])
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(2)
        (DIRECTORY / f"activation-{actual['InvocationID']}.json").write_text(json.dumps(actual, indent=2)+'\n')
        print(json.dumps(actual))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--activate', action='store_true')
    options = parser.parse_args()
    result = decision()
    print(json.dumps(result), flush=True)
    if options.activate:
        activate(result)
