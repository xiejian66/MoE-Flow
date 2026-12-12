"""Recompute request-level gains and losses for the development comparisons."""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from admission_effect import ROOT, RUNS, compare
from paired_results import requests
from score import index, load


def comparisons():
    # Each column uses one arrival list. Keep interrupted runs and reconnects distinct.
    mixed = '-01-mixed'
    burst = '-01-burst'
    low = '-k64-pressure-01'
    medium = '-k128-pressure-01'
    high = '-k256-pressure-01'
    native = 'S1-static-raw'
    routed = 'S1-backlog-raw'
    yield 'A1', 'A0-reference-graph' + mixed, 'A1-reference-graph' + mixed
    for change, parent, child, workloads in (
        ('A1', 'A0-reference-raw', 'A1-reference-raw', [low]),
        ('A2', 'A1-graph-raw', 'A2-graph-raw', [mixed, low]),
        ('A3', 'A2-graph-raw', 'A3-graph-raw', [mixed, low]),
        ('A4', 'A3-graph-raw', 'A4-graph-raw', [mixed, low]),
        ('A5', 'A4-graph-raw', 'A5-native-raw', [mixed, low]),
        ('C0', native, 'C0-fixed-raw', [mixed, low]),
        ('C1', 'C0-fixed-raw', 'C1-fixed-raw', [mixed, low]),
        ('C2', 'C0-fixed-raw', 'C2-fixed-raw', [mixed, low]),
        ('C3 fusion', 'C2-fixed-raw', 'C3-fixed-raw', [mixed, low]),
        ('C3 decode', 'C1-fixed-raw', 'C3-fixed-raw', [mixed, low]),
        ('C4', 'C0-fixed-raw', 'C4-fixed-raw', [mixed, low]),
        ('S1', native, routed, [mixed, burst, low]),
        ('S1 deadline', routed, 'S1-deadline-raw', [mixed, burst, low]),
        ('S1 guard', routed, 'S1-guard-raw', [mixed, burst, low]),
        ('S2 vs 512', 'S2-fixed512-raw', 'S2-adaptive-raw', [mixed, burst, low]),
        ('S2 vs 1024', 'S2-fixed1024-raw', 'S2-adaptive-raw', [mixed, burst, low]),
        ('S3', native, 'S3-cut25-raw', [mixed, burst]),
        ('S1+S3', routed, 'B-backlog-cut25-raw', [mixed, burst, low]),
        ('K1', 'K1-triton-bf16-raw', 'K1-triton-fp8-raw', [mixed, burst, low, '-01-kv-long8']),
        ('Q1', native, 'Q1-fixed-raw', [mixed]),
        ('S1 vs A2', 'A2-graph-raw', routed, [mixed, low]),
        ('S1 vs A3', 'A3-graph-raw', routed, [mixed, low]),
        ('S1 vs A2', 'A2-graph-raw', 'S1-backlog-cap-raw', [medium, high]),
        ('S1 vs A1', 'A1-reference-raw', routed, [low]),
        ('S1 vs A1', 'A1-reference-raw', 'S1-backlog-cap-raw', [medium]),
        ('S1 vs A3', 'A3-simple-raw', 'S1-backlog-cap-raw', [medium]),
    ):
        for suffix in workloads:
            yield change, parent + suffix, child + suffix

    yield 'S1 vs A1', 'A1-reference-raw-k256-pressure-02', 'S1-backlog-cap-raw' + high
    yield 'S1 vs A2', 'A2-fd-raw-r7p5-pressure-01', 'S1-fd-raw-r7p5-pressure-01'
    yield 'C1', 'C0-fixed-raw' + mixed, 'C1-fixed-reconnect' + mixed
    yield 'C3 decode', 'C1-fixed-reconnect' + mixed, 'C3-fixed-raw' + mixed
    for attempt in ('01', '02'):
        yield 'K1', 'K1-triton-bf16-raw-01-kv-long32', f'K1-triton-fp8-reconnect-{attempt}-kv-long32'
    for change, parent, child in (
        ('C4', 'C0-fixed-validation-01', 'C4-fixed-validation-01'),
        ('S1', 'S1-static-validation-02', 'S1-backlog-validation-02'),
        ('S1', 'S1-static-validation-fixed-reconnect-01', 'S1-backlog-validation-02'),
        ('S1+S3', 'S1-backlog-validation-02', 'B-backlog-cut25-validation-01'),
        ('S1 vs A1', 'A1-reference-graph-01', 'S1-backlog-validation-02'),
        ('S1 vs A2', 'A2-graph-sendlagecheck-02', 'S1-backlog-validation-02'),
        ('S1 vs A3', 'A3-simple-validation-01', 'S1-backlog-validation-02'),
    ):
        yield change, parent + '-validation-mixed', child + '-validation-mixed'
    # Only add a new comparison once both raw clocks have been assembled.
    # Incomplete attempts remain in the run table and their own failure records.
    def ready(parent,child):
        for rid in (parent,child):
            path=RUNS/rid/'engine/score.json'
            if not path.is_file():
                return False
            score=json.loads(path.read_bytes())
            if not score["send_valid"] or not score["matched_engine"]:
                return False
        return True
    for change, parent, child in (("B4 routing","B4-static","B4-backlog"),
                                  ("S2 main","S2-main1024","S2-main64")):
        for suffix in (mixed,burst,low,medium,"-r7p5-pressure-01",high):
            a,b=parent+"-raw"+suffix,child+"-raw"+suffix
            if ready(a,b):
                yield change,a,b
    for label in ("B4-static","B4-backlog"):
        for suffix in (mixed,burst,low,medium,"-r7p5-pressure-01",high):
            a=label+"-raw"+suffix
            b=("S1-fd-raw" if "r7p5" in suffix else
               "S1-backlog-cap-raw" if suffix in (medium,high) else routed)+suffix
            if ready(a,b):
                yield "S1 vs "+label,a,b
        a=label+"-validation-01-validation-mixed"
        b="S1-backlog-validation-02-validation-mixed"
        if ready(a,b):
            yield "S1 vs "+label,a,b
    a,b=(f"S2-main{n}-recheck-r7p5-pressure-01" for n in (1024,64))
    if ready(a,b):
        yield "S2 main recheck",a,b
    for change,a,b in (
        ("B4 routing","B4-static-validation-01","B4-backlog-validation-01"),
        ("S2 main","S1-backlog-validation-02","S2-main64-validation-01")):
        a+="-validation-mixed"
        b+="-validation-mixed"
        if ready(a,b):
            yield change,a,b


@lru_cache(maxsize=None)
def measured(run_id):
    folder = RUNS / run_id / 'engine'
    score = json.loads((folder / 'score.json').read_bytes())
    if not score['send_valid'] or not score['matched_engine']:
        raise ValueError(f'check injection or engine match for {run_id}')
    command = json.loads((folder / 'assemble-command.json').read_bytes())
    source = Path(command[1])
    manifest = RUNS.joinpath(*source.parts[source.parts.index('runs') + 1:])
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != score['manifest_sha256']:
        raise ValueError(f'manifest changed for {run_id}')
    plan = index(load(manifest))
    if any(not row['ignore_eos'] or row['max_tokens'] < 2 for row in plan.values()):
        raise ValueError('only fixed-length streaming replays are supported')
    return score, requests(folder, plan, score)


def paired(change, parent, child):
    left, before = measured(parent)
    right, after = measured(child)
    keys = ('manifest_sha256', 'window_start_s', 'window_duration_s', 'lag_limit_ms')
    if any(left[k] != right[k] for k in keys) or before.keys() != after.keys():
        raise ValueError(f'incompatible windows for {parent} and {child}')
    routed = [rid for rid in before if before[rid]['replica'] and after[rid]['replica']]
    row = dict(change=change, parent=parent, child=child, parent_scope=left['workload'],
               child_scope=right['workload'], planned=len(before), parent_complete=left['success'],
               child_complete=right['success'], both_routed=len(routed),
               same_replica_label=sum(before[rid]['replica'] == after[rid]['replica'] for rid in routed))
    for name, key in [('wsl', 'wsl_pass'), ('internal', 'internal_ok')]:
        changes = compare(before, after, key)['all']
        row[name + '_before'] = sum(r[key] for r in before.values())
        row[name + '_after'] = sum(r[key] for r in after.values())
        row[name + '_gained'] = changes['gained']
        row[name + '_lost'] = changes['lost']
        row[name + '_net'] = changes['gained'] - changes['lost']
    for endpoint, key in [('wsl', 'p95_of_request_chunk_p95_us'), ('internal', 'p95_of_request_itl_p95_us')]:
        row[endpoint + '_gap_tail_before_us'] = left[key]
        row[endpoint + '_gap_tail_after_us'] = right[key]
    row['manifest_sha256'] = left['manifest_sha256']
    return row


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=ROOT / 'report/development-pairs.csv')
    args = cli.parse_args()
    results = [paired(*pair) for pair in comparisons()]
    with args.out.open('w', newline='', encoding='utf-8-sig') as out:
        writer = csv.DictWriter(out, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f'{len(results)} comparisons from {measured.cache_info().currsize} runs')
