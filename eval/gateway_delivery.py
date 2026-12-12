"""Pair WSL-visible SSE blocks with the gateway write containing their final byte."""
import argparse
from array import array
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path

from score import index, load, percentile, rows_from


LIMIT_US = 100_000


def gateway_times(record, row):
    ends = array('Q')
    times = array('Q')
    for offset, stamp in record['writes']:
        if offset <= (ends[-1] if ends else 0) or (times and stamp < times[-1]):
            raise ValueError(f"invalid gateway write order: {row['request_id']}")
        ends.append(offset)
        times.append(stamp)
    if not ends or row['done_end_byte'] != ends[-1]:
        return None
    blocks = row['chunks']
    if (not 0 < blocks[0]['end_byte'] <= blocks[-1]['end_byte'] < ends[-1]
            or any(a['end_byte'] > b['end_byte'] or a['at_us'] > b['at_us']
                   for a, b in zip(blocks, blocks[1:]))):
        raise ValueError(f"invalid client SSE order: {row['request_id']}")
    return [times[bisect_left(ends, block['end_byte'])] for block in blocks]


def classification(gate, wsl):
    if gate > LIMIT_US:
        return 'both_over_100ms' if wsl > LIMIT_US else 'gateway_only_over_100ms'
    return 'wsl_only_over_100ms' if wsl > LIMIT_US else 'both_within_100ms'


def audit(replay, engine, gateway_log):
    score = json.loads((engine/'score.json').read_bytes())
    selected = index(load(engine/'per-request.jsonl'))
    if len(selected) != score['planned']:
        raise ValueError('incomplete scored request list')
    # Store only byte offsets and timestamps, including the unique response ID.
    # This allows reuse of the same request IDs in consecutive calibration runs.
    clients = {}
    reasons = Counter()
    seen = set()
    for c in rows_from(replay/'client.jsonl'):
        rid = c['request_id']
        if rid not in selected:
            continue
        if rid in seen or c['status'] != selected[rid]['status'] or c['scheduled_us'] != selected[rid]['planned_us']:
            raise ValueError(f'client identity mismatch: {rid}')
        seen.add(rid)
        if c['status'] != 'success':
            reasons['incomplete_stream'] += 1
        elif len(c['chunks']) < 2:
            reasons['fewer_than_two_blocks'] += 1
        elif not c.get('stream_id'):
            reasons['untraced'] += 1
        else:
            key = (rid, c['stream_id'])
            clients[key] = dict(request_id=rid, done_end_byte=c['done_end_byte'],
                                chunks=[dict(at_us=b['at_us'], end_byte=b['end_byte']) for b in c['chunks']])
    reasons['missing_client'] = len(selected) - len(seen)
    categories = ['both_within_100ms', 'wsl_only_over_100ms', 'gateway_only_over_100ms', 'both_over_100ms']
    requests = dict.fromkeys(categories, 0)
    gaps = dict.fromkeys(categories, 0)
    gate_p95, wsl_p95 = [], []
    largest = None
    matched = set()
    for rec in rows_from(gateway_log):
        if rec['event'] != 'end' or 'stream_id' not in rec:
            continue
        key = (rec['request_id'], rec['stream_id'])
        if key in matched:
            raise ValueError(f'duplicate gateway response: {key}')
        client = clients.pop(key, None)
        if client is None:
            continue
        matched.add(key)
        stamps = gateway_times(rec, client)
        if stamps is None:
            reasons['byte_length_mismatch'] += 1
            continue
        blocks = client['chunks']
        gate_intervals, wsl_intervals = [], []
        for i in range(1, len(blocks)):
            gate = stamps[i] - stamps[i-1]
            wsl = blocks[i]['at_us'] - blocks[i-1]['at_us']
            gate_intervals.append(gate)
            wsl_intervals.append(wsl)
            gaps[classification(gate, wsl)] += 1
            if largest is None or wsl - gate > largest['change_us']:
                largest = dict(request_id=key[0], stream_id=key[1], block_index_from_zero=i,
                               gateway_gap_us=gate, wsl_gap_us=wsl, change_us=wsl-gate)
        gate = percentile(gate_intervals)
        wsl = percentile(wsl_intervals)
        if wsl != selected[key[0]]['client_chunk_p95_us']:
            raise ValueError(f'client P95 differs from score: {key[0]}')
        gate_p95.append(gate)
        wsl_p95.append(wsl)
        requests[classification(gate, wsl)] += 1
    reasons['missing_gateway_end'] = len(clients)
    return dict(client_run_id=score['client_run_id'], manifest_sha256=score['manifest_sha256'],
                planned=score['planned'], paired=len(gate_p95), excluded=dict(+reasons), **requests,
                gateway_p95_of_p95_us=percentile(gate_p95), wsl_p95_of_p95_us=percentile(wsl_p95),
                matched_gap_count=sum(gaps.values()), individual_gaps=gaps, largest_gap_increase=largest,
                comparison='Per-request P95 of identical visible SSE blocks. Includes gateway writes, tunnel, '
                           'transport and client processing. Gap changes measure timing variation, not one-way latency.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('replay', type=Path)
    cli.add_argument('engine', type=Path)
    cli.add_argument('gateway_log', type=Path)
    args = cli.parse_args()
    print(json.dumps(audit(args.replay, args.engine, args.gateway_log), indent=2))
