"""Assemble the prespecified development decisions without reading the holdout."""
import argparse
import csv
import json
from pathlib import Path

from freeze_contract import BF16, save
from layout import ROOT
from transport_mode import decision


def choose_high_control(scores):
    def rank(rate):
        s = scores[rate]
        valid = s["send_valid"] and s["matched_engine"] and s.get("drain_confirmed", False)
        if not valid:
            return (0, 0, 0, -rate)
        coverage = s["progress"]["fraction_at_or_above"]["64"]
        if coverage >= .90:
            return (2, s["goodput_rps"], coverage, -rate)
        return (1, coverage, s["goodput_rps"], -rate)
    return max(scores, key=rank)


def selection():
    evidence = []

    def record(name):
        path = ROOT/'runs'/name
        raw = path.read_bytes()
        if not raw:
            raise ValueError(f'empty source: {path}')
        evidence.append(path.relative_to(ROOT).as_posix())
        if path.suffix == '.json':
            return json.loads(raw)

    def layout(name):
        cfg = record(name)
        cfg.pop('run_id')
        return cfg

    solo = layout('fd-retest-protocol/A2-fd.json')
    routed = layout('fd-retest-protocol/S1-fd.json')
    b4 = layout('B4-protocol/start.json')
    record('B4-protocol/设计.md')
    record('deployment-audit-1212/select_wire.json')
    record('deployment-audit-1212/select_wire.patch')
    record('deployment-audit-1212/deployed/cuda/select_wire.py')
    chosen = record('B4-compare-01/capacity-choice.json')
    if chosen['chosen'] not in chosen['eligible'] or chosen['chosen'] not in ('B4-static', 'B4-backlog'):
        raise ValueError('unknown or ineligible four-replica router')
    b4['policy'] = chosen['chosen'].removeprefix('B4-')
    record('B4-compare-01/summary.csv')
    record(f"{chosen['chosen']}-capacity-queue-01/capacity-bracket.json")
    high = record("B4-protocol/high-load.json")
    for path in high["trigger"]:
        record(path.removeprefix("runs/"))
    if high["rates"] != [7.5,10] or high["repeats"] != 3 or high["positions"] != ["before","after","after"]:
        raise ValueError("unrecognized B4 extension")
    samples = {}
    for rate,slot in ((7.5,"r7p5"),(10,"k256")):
        item = record(f"{chosen['chosen']}-raw-{slot}-pressure-01/engine/score.json")
        if (item['window_duration_s'] != 60 or item["planned"] != 60*rate
                or item["manifest_sha256"] != record(f"dev-pressure-v1/{slot}/schedule.json")["sha256"]):
            raise ValueError(f"unexpected B4 calibration sample at {rate}")
        samples[rate]=item
    extra_control=dict(label="B4",rate=choose_high_control(samples),positions=high["positions"],scope=high["scope"])
    record('S1-backlog-capacity-bracket.json')
    record('HW0-refresh-01-handoff/complete')
    route=record("WSL-route-01/choice.json")
    route_summary=record("WSL-route-01/summary.json")
    from route_pair import analyze, choice, DIRECTORY
    if route_summary!=analyze(DIRECTORY) or route!=choice(route_summary):
        raise ValueError("route choice does not match the archived SSE frames")
    for path in record("WSL-route-protocol/registration.json")["evidence"]:
        record(path.removeprefix("runs/"))
    transport = record('WSL-model-transport-01/choice.json')
    if transport != decision():
        raise ValueError('transport choice conflicts with the registered crossover')
    if transport['summary_sha256']:
        record('WSL-model-transport-01/summary.json')
    for path in record('WSL-model-transport-protocol/registration.json')['evidence']:
        record(path.removeprefix('runs/'))
    budget_plan = record('server-budget-1212/registration.json')
    if (budget_plan['primary_order'] != [['A1','A2','B'],['A2','B','A1'],['B','A1','A2']]
            or budget_plan['quality_order'] != ['A0','A1','B'] or budget_plan['nll_workers'] != 8):
        raise ValueError("unregistered server time allocation")
    ordinary = record('S1-paced-protocol/admission-effect.json')
    for trial in (1, 2):
        filename = f'S1-paced-diagnostic-{trial:02d}/admission-effect.json'
        if (ROOT/'runs'/filename).is_file():
            paced = record(filename)
            if (paced['manifest_sha256'] != ordinary['manifest_sha256'] or len(paced['pairs']) != 2
                    or len(paced['runs']) != 4):
                raise ValueError('incomplete arrival-control diagnostic')
            break
    else:
        # Pre-seal time reduction. Retain the interrupted attempt, never classify it as a pair.
        before = record('S1-paced-diagnostic-01-g1-static/tunnel-before.json')
        after = record('S1-paced-diagnostic-01-g1-static/tunnel-after.json')
        if before['InvocationID'] == after['InvocationID']:
            raise ValueError('unverified admission interruption')
        for n,policy in enumerate(('static','backlog','backlog','static'),1):
            record(f'S1-paced-diagnostic-01-g{n}-{policy}/staged-responses.jsonl')
        budget_plan['paced_diagnostic'] = 'invalid: first tunnel changed'
    record('S1-backlog-validation-02-validation-mixed/engine/score.json')
    routing_quality = record('S1-backlog-validation-02-validation-quality/quality-paired.json')
    if (not routing_quality['paired_complete'] or routing_quality['complete_paired_questions'] != 33
            or not routing_quality['within_point_tolerances']):
        raise ValueError('router validation failed')
    record('S2-ep6-protocol/设计.md')
    record('S2-ep6-compare-01/summary.csv')
    record('S2-ep6-compare-01/main-budget-steps.csv')
    budget = record('S2-ep6-compare-01/development-choice.json')
    if budget['validate']:
        record('S2-ep6-compare-01/validation-quality.json')
    promote = budget['validate'] and budget['validation']['selected']
    if budget['chosen'] != ('S2-main64' if promote else 'S1-backlog'):
        raise ValueError('main scheduling selection is inconsistent with validation')
    controls = dict(A3=dict(solo, layout='A3'),
                    A4=dict(layout='A4', policy='static', weights=[3, 1], env=solo['env']),
                    A5=dict(routed, policy='static'), B4=b4)
    candidate = routed
    calibrated = ['A1-reference', 'A2-fd', 'S1-fd', chosen['chosen']]
    if promote:
        candidate = layout('S2-ep6-protocol/limited.json')
        calibrated.append('S2-main64')
        controls['S1'] = routed
    schedules = {}
    for tag in calibrated:
        filename = f'{tag}-relative-01/summary.csv'
        record(filename)
        with (ROOT/'runs'/filename).open(encoding='utf-8-sig') as stream:
            rows = [r for r in csv.DictReader(stream) if r['status'] != 'invalid']
        manifests = {r['factor']: r['manifest_sha256'] for r in rows}
        drained = record(f'{tag}-relative-01/drained.json')
        if (not drained['drained'] or len(rows) != 5 or len(manifests) != 5
                or any(r['tag'] != tag or r['send_valid'] != 'True' or r['matched_engine'] != 'True'
                       or r['drain_confirmed'] != 'True' for r in rows)
                or (schedules and schedules != manifests)):
            raise ValueError(f'incomplete or mismatched relative calibration for {tag}')
        schedules = manifests
    for name in ('CUDA-review-01/evidence.md', 'K1-review-01/evidence.md',
                 'R0-prefreeze-01/outcome.md', 'Q1-cross-layer-weight-sample-01/mse.json'):
        record(name)
    quality = record('A0-reference-pairs-01/A1-reference-graph-01-validation-quality/quality-paired.json')
    if not quality['paired_complete'] or quality['complete_paired_questions'] != 33:
        raise ValueError('review incomplete validation against BF16')
    variants = dict(A1=dict(solo, layout='A1'), A2=solo, B=candidate)
    if any(cfg['env'] != solo['env'] for cfg in [*controls.values(), *variants.values()]):
        raise ValueError('common graph settings differ')
    return dict(primary_rps=2.5, start_s=40, duration_s=620, lag_limit_ms=20, timeout_s=120,
                wsl_transport=transport, extra_high_control=extra_control,
                variants=variants, simple_controls=controls,
                quality_reference=dict(solo, layout='A0', model=BF16),
                w4_validation_vs_bf16={key: quality[key] for key in ('complete_paired_questions',
                    'delta_f1_points', 'delta_nll_nat_per_token', 'within_point_tolerances')},
                component_controls={'A1': 'A0', 'A2': 'A1', 'A3': 'A2', 'A4': 'A3', 'A5': 'A4',
                                    **({'S1': 'A5', 'B': 'S1'} if promote else {'B': 'A5'})},
                selection_evidence=evidence, server_budget=budget_plan)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    save(cli.parse_args().out, selection())
