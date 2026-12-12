"""Decompose normal S1 validation and check the separate server-paced ABBA replay."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'eval'))
from gateway_delivery import gateway_times
from score import index, load, percentile, rows_from

RUNS = ROOT / 'runs'
MANIFEST = RUNS / 'validation-input-v1/mixed-96.jsonl'
SHA = 'ad446dd706e5c661f48d7b3f455a57e6293ae8efa610ab708683aba3b074f96c'
OBSERVED = ('S1-static-validation-02', 'S1-static-validation-fixed-reconnect-01',
            'S1-backlog-validation-02')
POLICIES = ('static', 'backlog', 'backlog', 'static')


def gap(stamps):
    return percentile([b - a for a, b in zip(stamps, stamps[1:])])


def request_metrics(plan, routes, tokens, clients, ends=None):
    rows = {}
    for rid, spec in plan.items():
        route = routes.get(rid, {})
        result = tokens.get(rid, {})
        client = clients[rid]
        times = result.get('token_times_us', [])
        if route and route['input_tokens'] != spec['input_tokens']:
            raise ValueError(f'wrong input length at gateway for {rid}')
        if times and (not route or result['prompt_tokens'] != spec['input_tokens']
                      or not route['server_us'] <= times[0] <= times[-1] <= result['server_end_us']
                      or any(a > b for a, b in zip(times, times[1:]))):
            raise ValueError(f'inconsistent token timeline for {rid}')
        complete = result.get('finish_reason') == 'length' and len(times) == spec['max_tokens']
        first = times[0] - route['server_us'] if times else None
        itl = gap(times)
        limit = 2_000_000 if spec['input_tokens'] <= 2048 else 8_000_000
        internal = complete and first <= limit and itl is not None and itl <= 100_000
        row = dict(request_id=rid, replica=route.get('replica'), internal_ok=internal,
                   server_complete=complete, route_to_first_us=first, itl_p95_us=itl,
                   wsl_complete=client['status'] == 'success')
        if ends is None:
            residual = None
            if first is not None and client['ttft_us'] is not None and row['wsl_complete']:
                residual = client['ttft_us'] - first
            row.update(wsl_pass=client['passes'], wsl_gap_p95_us=client['client_chunk_p95_us'],
                       outside_first_us=residual)
        else:
            end = ends[rid]
            if (not complete or not row['wsl_complete'] or end['upstream_status'] != 200
                    or not client.get('stream_id') or end.get('stream_id') != client['stream_id']
                    or end['replica'] != route['replica'] or client['finish_reason'] != 'length'
                    or client['usage']['completion_tokens'] != len(times)
                    or client['usage']['prompt_tokens'] != spec['input_tokens']):
                raise ValueError(f'incomplete or mismatched stream for {rid}')
            writes = gateway_times(end, client)
            if not writes:
                raise ValueError(f'gateway byte trace mismatch for {rid}')
            row.update(gate_gap_p95_us=gap(writes), wsl_gap_p95_us=gap([c['at_us'] for c in client['chunks']]),
                       late_us=route['server_us'] - route['target_us'])
        rows[rid] = row
    return rows


def summarize(rows, routes):
    stamps = [r['server_us'] for r in routes.values()]
    out = dict(admissions=len(stamps), span_us=max(stamps) - min(stamps))
    for key in next(iter(rows.values())):
        values = [row[key] for row in rows.values() if row[key] is not None]
        if key.endswith('_us'):
            out['p95_' + key] = percentile(values)
        elif values and isinstance(values[0], bool):
            out[key] = sum(values)
    return out


def ordinary(folder, plan):
    engine = folder / 'engine'
    score = json.loads((engine / 'score.json').read_bytes())
    clients = index(load(engine / 'per-request.jsonl'))
    routes = index(load(engine / 'routes.jsonl'))
    tokens = index(load(engine / 'tokens.jsonl'))
    if (score['manifest_sha256'] != SHA or clients.keys() != plan.keys()
            or not tokens.keys() <= routes.keys() <= plan.keys()
            or len({c['planned_us'] - plan[rid]['arrival_offset_us'] for rid, c in clients.items()}) != 1):
        raise ValueError(f'unmatched validation trace for {folder.name}')
    rows = request_metrics(plan, routes, tokens, clients)
    result = summarize(rows, routes)
    if result['wsl_pass'] != score['passes'] or result['wsl_complete'] != score['success']:
        raise ValueError('WSL totals differ from original scoring')
    return rows, result


def boundary(folder, side, policy):
    receipt = load(folder / f'{side}.jsonl')[-1]
    state = receipt['state']
    tunnel = json.loads((folder / f'tunnel-{side}.json').read_bytes())
    if (not receipt['drained'] or state['policy'] != policy or state['diagnostic_arrivals'] != 96
            or [r['name'] for r in state['replicas']] != ['main', 'aux'] or tunnel['ActiveState'] != 'active'):
        raise ValueError(f'invalid {side} state for {folder.name}')
    identity = (tunnel['boot_id'], tunnel['InvocationID'], tunnel['MainPID'], tunnel['NRestarts'])
    return state['server_us'], identity


def controlled(folder, plan, events, policy):
    start, identity = boundary(folder, 'before', policy)
    stop, final = boundary(folder, 'after', policy)
    log = load(folder / 'routes.jsonl')
    routes = index([e for e in log if e['event'] == 'route'])
    ends = index([e for e in log if e['event'] == 'end'])
    clients = index(load(folder / 'staged-responses.jsonl'))
    tokens = index([e for e in events if start <= e['server_end_us'] <= stop])
    if (identity != final or list(routes) != list(plan)
            or not clients.keys() == tokens.keys() == ends.keys() == plan.keys()):
        raise ValueError(f'interrupted or reordered trace for {folder.name}')
    origins = {r['target_us'] - plan[rid]['arrival_offset_us'] for rid, r in routes.items()}
    staged = [r['staged_us'] for r in routes.values()]
    if len(origins) != 1 or min(staged) < start or max(staged) + 2_000_000 > min(origins):
        raise ValueError('release clock mismatch')
    rows = request_metrics(plan, routes, tokens, clients, ends)
    result = summarize(rows, routes)
    late = [r['late_us'] for r in rows.values()]
    result['p99_late_us'] = percentile(late, .99)
    if min(late) < 0 or result['p99_late_us'] > 20_000:
        raise ValueError(f'release timing outside registration for {folder.name}')
    return rows, result, identity


def compare(static, backlog, key):
    changes = defaultdict(lambda: dict(total=0, gained=0, lost=0))
    for rid, left in static.items():
        right = backlog[rid]
        for category in ('all', f"{left['replica']}_to_{right['replica']}"):
            counts = changes[category]
            counts['total'] += 1
            counts['gained'] += right[key] and not left[key]
            counts['lost'] += left[key] and not right[key]
    return changes


def main(trial):
    plan = index(load(MANIFEST))
    if len(plan) != 96 or hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != SHA:
        raise ValueError('validation manifest changed')
    offsets = [r['arrival_offset_us'] for r in plan.values()]
    summary = dict(manifest_sha256=SHA, plan_span_us=max(offsets) - min(offsets), runs={}, pairs=[])
    periods = []
    if trial is None:
        directory = RUNS / 'S1-paced-protocol'
        for name in OBSERVED:
            folder = RUNS / (name + '-validation-mixed')
            rows, summary['runs'][folder.name] = ordinary(folder, plan)
            periods.append(rows)
        pairs = [(1, 2)]
    else:
        directory = RUNS / f'S1-paced-diagnostic-{trial:02d}'
        if (directory / 'manifest.sha256').read_text().strip() != SHA:
            raise ValueError('staged workload differs')
        events = [e for group in ('ep6', 'pp2')
                  for path in (RUNS / f'{directory.name}-{group}').glob('tokens-*.jsonl')
                  for e in rows_from(path) if e['request_id'] in plan]
        identities = set()
        for n, policy in enumerate(POLICIES, 1):
            folder = RUNS / f'{directory.name}-g{n}-{policy}'
            rows, summary['runs'][folder.name], identity = controlled(folder, plan, events, policy)
            periods.append(rows)
            identities.add(identity)
        if len(identities) != 1:
            raise ValueError('tunnel changed during diagnostic')
        pairs = [(0, 1), (3, 2)]
    names = list(summary['runs'])
    for i, j in pairs:
        pair = dict(static=names[i], backlog=names[j], internal=compare(periods[i], periods[j], 'internal_ok'))
        if trial is None:
            pair['wsl'] = compare(periods[i], periods[j], 'wsl_pass')
        summary['pairs'].append(pair)
    with (directory / 'admission-requests.csv').open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=['run', *next(iter(periods[0].values()))])
        writer.writeheader()
        for name, period in zip(names, periods):
            writer.writerows(dict(run=name, **r) for r in period.values())
    (directory / 'admission-effect.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--trial', type=int, choices=range(1, 100))
    main(cli.parse_args().trial)
