"""Check how eight matched short or long admissions interrupt existing decodes."""
import argparse
from bisect import bisect_right
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from burst_recovery import measure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'eval'))
from gateway_delivery import audit
from score import index, load, percentile

RUNS = ROOT/'runs'
GAP_US = 100_000
HORIZON_US = 2_000_000


def read_inputs():
    inputs = {}
    for kind in ['short', 'long']:
        path = RUNS/'dev-load-burst-01'/kind/'manifest.jsonl'
        inputs[kind] = load(path)
        if len(inputs[kind]) != 408:
            raise ValueError('incomplete intervention')
        index(inputs[kind])
    for i, (short, long) in enumerate(zip(inputs['short'], inputs['long'])):
        if i < 400 and short != long:
            raise ValueError('background differs')
        fields = ['request_id', 'doc_id', 'sample_id', 'max_tokens', 'arrival_offset_us', 'ignore_eos']
        if any(short[k] != long[k] for k in fields) or short['arrival_offset_us'] != 100_000*i:
            raise ValueError('unmatched arrival or sample')
        if i >= 400 and (short['input_tokens'] > 128 or long['input_tokens'] <= 2048):
            raise ValueError('invalid intervention length')
    return inputs


def observe(times, t):
    i = bisect_right(times, t)
    if i < 2 or times[i-1] <= t-GAP_US:
        return None
    gaps = [b-a for a, b in zip(times[i-1:], times[i:]) if a < t+HORIZON_US]
    return dict(previous_us=t-times[i-1], next_us=times[i]-t if gaps else None,
                max_gap_us=max(gaps, default=None), gaps=len(gaps), over_100ms=sum(g>GAP_US for g in gaps))


def stats(records):
    usable = [r for r in records if r['gaps']]
    return dict(streams=len(records), missing_next=len(records)-len(usable),
                wait_p50_us=percentile([r['next_us'] for r in usable], .5),
                wait_p95_us=percentile([r['next_us'] for r in usable]),
                max_gap_p95_us=percentile([r['max_gap_us'] for r in usable]),
                interrupted=sum(r['over_100ms']>0 for r in usable),
                over_100ms=sum(r['over_100ms'] for r in usable), gaps=sum(r['gaps'] for r in usable))


def evaluate(label, kind, manifest, attempt):
    run = RUNS/f'{label}-inject-{kind}-{attempt:02d}'
    engine = run/'engine'
    score = json.loads((engine/'score.json').read_bytes())
    args = json.loads((engine/'assemble-command.json').read_bytes())
    gateway = RUNS/Path(args[args.index('--gateway-log')+1]).parent.name/'routes.jsonl'
    path = RUNS/'dev-load-burst-01'/kind/'manifest.jsonl'
    if score['manifest_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest() or score['planned'] != len(manifest):
        raise ValueError(f'wrong measurement: {run.name}')
    requests = index(load(engine/'per-request.jsonl'))
    routes = index(load(engine/'routes.jsonl'))
    outputs = index(load(engine/'tokens.jsonl'))
    planned = index(manifest)
    if planned.keys() != requests.keys() or not routes.keys() <= planned.keys() or not outputs.keys() <= routes.keys():
        raise ValueError('unmatched IDs')
    tail = [m['request_id'] for m in manifest[400:]]
    arrival = [routes[r]['server_us'] for r in tail if r in routes]
    t = min(arrival, default=None)
    streams = {}
    excluded = Counter()
    for m in manifest[:400]:
        rid = m['request_id']
        if t is None:
            excluded['no_injected_arrival'] += 1
        elif rid not in routes:
            excluded['no_route'] += 1
        elif routes[rid]['server_us'] > t:
            excluded['late_route'] += 1
        elif rid not in outputs:
            excluded['no_output_record'] += 1
        elif outputs[rid]['server_end_us'] <= t:
            excluded['already_ended'] += 1
        else:
            obs = observe(outputs[rid]['token_times_us'], t)
            if obs is None:
                excluded['no_recent_decode'] += 1
            else:
                streams[rid] = dict(replica=routes[rid]['replica'], **obs)
    groups = sorted({r['replica'] for r in routes.values()})
    ttft = [requests[r]['ttft_us'] for r in tail if requests[r]['ttft_us'] is not None]
    return dict(run_id=run.name, manifest_sha256=score['manifest_sha256'], planned=len(requests),
                success=score['success'], passes=score['passes'], send_valid=score['send_valid'],
                matched=score['matched_engine'], drained=score['drain_confirmed'],
                first_route_us=t, injection_span_us=max(arrival)-t if arrival else None,
                injected=len(tail), injected_routed=len(arrival),
                injected_tokens=[planned[r]['input_tokens'] for r in tail],
                injected_groups=dict(Counter(routes[r]['replica'] for r in tail if r in routes)),
                injected_success=sum(requests[r]['status']=='success' for r in tail),
                injected_ttft_count=len(ttft), injected_ttft_p95_us=percentile(ttft),
                injected_ttft_pass=sum(bool(requests[r]['ttft_ok']) for r in tail),
                excluded_background=dict(excluded), active=stats(list(streams.values())),
                replicas={g:stats([r for r in streams.values() if r['replica']==g]) for g in groups},
                streams=streams, recovery=measure(engine, gateway, run/'replay/client.jsonl') if routes else {},
                delivery=audit(run/'replay', engine, gateway))


def millis(value):
    return '缺失' if value is None else f'{value/1000:.2f}'


def main(label, attempt):
    results = {kind:evaluate(label, kind, data, attempt) for kind, data in read_inputs().items()}
    common = sorted(results['short']['streams'].keys() & results['long']['streams'].keys())
    lines = [f'# {label} 已有流在新请求进入时的停顿', '',
             'WSL 开环每秒发送 10 条。前 400 条完全一致，固定输出 256 个 token。第 40 秒起追加同一批 8 份文档的短版或长版，各输出 64 个 token。以首条追加请求到达网关为零点，统计当时尚未结束、此前 100 ms 内已提交非首 token 的后台请求。', '',
             '| 回放 | 完整返回 | 发压有效 | 追加到达 | 注入持续 ms | 活跃流 | 共同活跃流 | 等下一个 token P95 ms | 最长停顿 P95 ms | 出现超过 100 ms 停顿的流 | 新请求首字 P95 ms | 末条入场至排空 s |',
             '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for kind, data in results.items():
        data['common'] = stats([data['streams'][rid] for rid in common])
        subset = data['common']
        lines.append(f"| [{kind}](../{data['run_id']}/engine/score.json) | {data['success']}/408 | {data['send_valid']} | "
                     f"{data['injected_routed']}/8 | {millis(data['injection_span_us'])} | {data['active']['streams']} | {subset['streams']} | "
                     f"{millis(subset['wait_p95_us'])} | {millis(subset['max_gap_p95_us'])} | {subset['interrupted']} | "
                     f"{millis(data['injected_ttft_p95_us'])} | {data['recovery'].get('last_route_to_last_gateway_end_s')} |")
    if any(data['injected_routed'] < 8 or not data['send_valid'] or not data['matched'] for data in results.values()):
        lines += ['', '**本轮干扰对照缺少完整入场或有效计时证据。** 保留原始失败数。若追加请求全部未到网关，干扰时刻和共同活跃流的停顿无法测量。']
    lines += ['', '停顿列在两轮共同活跃的请求中计算。逐流取与入场后 2 秒相交的最长相邻 token 间隔，跨界间隔保留全长。没有后续 token 的流单独记数。新请求首字在 WSL 计时，其余间隔在服务器单调时钟计时。', '',
              '先短后长各一次。实际入场跨度、背景负载和选组会变化。该诊断只描述本次扰动，不能单凭它估计因果效应或持续容量。', '',
              f'[完整记录](comparison.json)含所有活跃流、分组、缺失、排空及同一内容块的计时覆盖。复算运行 `python analysis/injection.py {label} --attempt {attempt}`。']
    out = RUNS/f'{label}-injection-audit-{attempt:02d}'
    out.mkdir(exist_ok=True)
    (out/'comparison.json').write_text(json.dumps(results, indent=2)+'\n', encoding='utf8')
    (out/'evidence.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    print('\n'.join(lines[6:8]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label', choices=['A2', 'A2-fd', 'S1-fd', 'S2-main1024', 'S2-main64'])
    parser.add_argument('--attempt', type=int, choices=range(1, 4), default=1)
    args = parser.parse_args()
    main(args.label, args.attempt)
