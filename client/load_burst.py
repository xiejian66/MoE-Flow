"""Inject eight matched prompts after 40 seconds of open-loop generation at 10 requests/s."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path('runs')
INPUTS = RUNS/'dev-load-burst-01'
SERVICES = {
    'A2': ('G16-solo-native', ['A2-ep7-clean-02']),
    'A2-fd': ('A2-fd-dev-01-gateway', ['A2-fd-dev-01-ep7']),
    'S1-fd': ('S1-fd-dev-01-gateway', ['S1-fd-dev-01-ep6', 'S1-fd-dev-01-pp2']),
    'S2-main1024': ('S2-ep6-cap1024-01-gateway', ['S2-ep6-cap1024-01-ep6', 'S2-ep6-cap1024-01-pp2']),
    'S2-main64': ('S2-ep6-cap64-01-gateway', ['S2-ep6-cap64-01-ep6', 'S2-ep6-cap64-01-pp2']),
}


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def prepare():
    base = rows(RUNS/'dev-pressure-v1/k256/manifest.jsonl')
    burst = rows(RUNS/'client-input-v1/dev-burst-32.jsonl')
    if len(base) < 400 or len(burst) != 32:
        raise ValueError('incomplete source manifests')
    for i in range(24, 32):
        if (base[i]['sample_id'] != burst[i]['sample_id'] or base[i]['doc_id'] != burst[i]['doc_id']
                or base[i]['input_tokens'] > 128 or burst[i]['input_tokens'] <= 2048):
            raise ValueError('expected paired short and long contexts from the same documents')
    for label, tail in [('short', base[24:32]), ('long', burst[24:32])]:
        directory = INPUTS/label
        directory.mkdir(parents=True, exist_ok=True)
        data = []
        for i, source in enumerate(base[:400] + tail):
            n = 256 if i < 400 else 64
            row = dict(source, request_id=f'development-injection-{i}', arrival_offset_us=100_000*i,
                       max_tokens=n, output_tokens_target=n)
            data.append(json.dumps(row, ensure_ascii=False, separators=(',', ':'))+'\n')
        raw = ''.join(data).encode()
        protocol = dict(split='development', warmup_s=0, window_duration_s=40.8, offered_rate=10,
                        intervention=label, background=400, injected=8, sha256=hashlib.sha256(raw).hexdigest())
        for name, content in [('manifest.jsonl', raw), ('schedule.json', json.dumps(protocol, indent=2).encode())]:
            file = directory/name
            if file.exists():
                if file.read_bytes() != content:
                    raise ValueError(f'input changed: {file}')
            else:
                file.write_bytes(content)


def run(label, attempt):
    gateway, services = SERVICES[label]
    with (RUNS/'.client-queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if label == 'A2' and ((RUNS/'ep-sequence-01/A1.ready').exists() or
                              not (RUNS/'A2-reference-client-queue-01/drained.json').is_file()):
            raise RuntimeError('outside the A2 handoff')
        if label == 'A2':
            check = 'cd /workspace/moe/high-concurrency-20261211 && test "$(readlink /proc/$(cat runs/A2-ep7-clean-02/serve.pid)/fd/1)" = "$PWD/runs/A2-ep7-clean-02/serve.log"'
            subprocess.run(['bash', 'ops/remote.sh', check], check=True)
        for kind in ['short', 'long']:
            dest = RUNS/f'{label}-inject-{kind}-{attempt:02d}'
            if not dest.exists():
                subprocess.run([sys.executable, 'client/window_round.py', INPUTS/kind, dest,
                                '--workload', 'development'], check=True)
            elif not (dest/'replay/score.json').is_file():
                subprocess.run([sys.executable, 'eval/resume_window.py', INPUTS/kind, dest,
                                RUNS/gateway/'routes.jsonl', *(RUNS/s for s in services)], check=True)
            if not rows(dest/'drain.jsonl')[-1].get('drained'):
                raise RuntimeError(f'{dest} has not drained')
            print(dest, gateway, services, flush=True)


def recover(label, attempt):
    gateway, services = SERVICES[label]
    for kind in ['short', 'long']:
        dest = RUNS/f'{label}-inject-{kind}-{attempt:02d}'
        if not (dest/'engine/score.json').is_file():
            subprocess.run([sys.executable, 'eval/recover_window.py', dest,
                            '--gateway', RUNS/gateway/'routes.jsonl', '--services',
                            *(RUNS/name for name in services), '--wait-s', '180', '--sync-after-s', '80'], check=True)
    subprocess.run([sys.executable, 'analysis/injection.py', label, '--attempt', str(attempt)], check=True)
    path = RUNS/f'{label}-injection-audit-{attempt:02d}'/'comparison.json'
    results = json.loads(path.read_bytes())
    return all(result['injected_routed'] == 8 and result['send_valid'] and result['matched']
               for result in results.values())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('layout', nargs='?', choices=SERVICES)
    cli.add_argument('--recover-only', action='store_true')
    args = cli.parse_args()
    if Path.cwd() != ROOT:
        cli.error('start from the package root')
    prepare()
    if args.layout:
        for attempt in range(1, 4):
            if args.recover_only and not (RUNS/f'{args.layout}-inject-long-{attempt:02d}').exists():
                break
            if not args.recover_only:
                run(args.layout, attempt)
            if recover(args.layout, attempt):
                break
            print(f'{args.layout} pair {attempt} lacks valid injection or matched records', flush=True)
