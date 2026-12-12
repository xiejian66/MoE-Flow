"""Run B4 and main-group S2 development slots from WSL with explicit decision points."""
import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from layout import GATE, GROUPS, ROOT, launch, remote, stop, verify_live
from paired_rounds import snapshot_tunnel, until_free
from switch_gateway import switch


RUNS = ROOT/"runs"
BACKLOG = "G17-backlog-B4"
STATIC = "G18-static-B4"


def config(name):
    return json.loads((RUNS/name).read_bytes())


def start(cfg):
    directory = RUNS/cfg["run_id"]
    if directory.exists():
        if json.loads((directory/"layout.json").read_bytes()) != cfg:
            raise ValueError(f"deployment identity changed: {directory.name}")
        return
    until_free()
    launch(cfg, directory)


def phase(cfg, label, kind, gateway):
    group = GROUPS[cfg["layout"]]
    names = group if len(group) == 4 else ["main", "aux"]
    services = [f"{cfg['run_id']}-{g}" for g in group]
    queue = RUNS/f"{label}-{kind}-queue-01"
    marker = queue/"drained.json"
    if not marker.exists():
        verify_live(cfg, gateway)
        subprocess.run([sys.executable, "client/layout_round.py", label, kind, gateway, *services],
                       cwd=ROOT, check=True)
    job = json.loads((queue/"job.json").read_bytes())
    receipt = json.loads(marker.read_bytes())
    state = receipt["state"]
    policy = "static" if label == "B4-static" else "backlog"
    if (job["gateway"] != gateway or job["services"] != dict(zip(names, services))
            or not receipt["drained"] or state["policy"] != policy
            or [r["name"] for r in state["replicas"]] != names):
        raise ValueError(f"wrong configuration or drain receipt for {queue.name}")
    if (queue/"last-sample.json").is_file():
        return
    time.sleep(3)
    for _ in range(5):
        tail = remote(f"tail -n 30 {GATE}/runs/{gateway}/routes.jsonl", retry_safe=True)
        for line in reversed(tail.splitlines()):
            row = json.loads(line)
            if row["event"] == "sample" and row["server_us"] >= state["server_us"]:
                (queue/"last-sample.json").write_text(line+"\n")
                print(f"{queue.name} drained at {state['server_us']}", flush=True)
                return
        time.sleep(3)
    raise RuntimeError(f"missing post-drain sample for {gateway}")


def change(cfg, previous, new, policy):
    if not (RUNS/new/"wsl-entry.json").is_file():
        verify_live(cfg, previous)
        specs = [f"{group},{port},1" for port, group in enumerate(GROUPS["B4"], 18101)]
        switch(argparse.Namespace(previous=previous, new=new, policy=policy, replica=specs, calibration=None))
    verify_live(cfg, new)


def relative_rates(cfg, label, gateway):
    verify_live(cfg, gateway)
    services = [f"{cfg['run_id']}-{group}" for group in GROUPS[cfg['layout']]]
    subprocess.run([sys.executable, 'client/relative_rates.py', label, gateway, *services],
                   cwd=ROOT, check=True)
    if not (RUNS/f'{label}-relative-01/drained.json').is_file():
        raise RuntimeError(f'missing post-calibration drain for {label}')


def compare_scheduler(cfg, label):
    gateway = cfg["run_id"]+"-gateway"
    phase(cfg, label, "compare", gateway)
    verify_live(cfg, gateway)
    subprocess.run([sys.executable, "client/load_burst.py", label], cwd=ROOT, check=True)


def retest_high_load(label):
    cfg = config(f"fd-retest-protocol/{label}.json")
    directory = RUNS/cfg['run_id']
    if (directory/'recovered').is_file():
        return
    gateway = cfg['run_id']+'-gateway'
    start(cfg)
    verify_live(cfg)
    limits = remote(f"cat {GATE}/runs/{gateway}/nofile.txt", retry_safe=True)
    if int(dict(line.split('=') for line in limits.splitlines())['after']) < 8192:
        raise RuntimeError('gateway still has a low file limit')
    services = [RUNS/f"{cfg['run_id']}-{group}" for group in GROUPS[cfg['layout']]]
    subprocess.run([sys.executable, 'client/load_burst.py', label], cwd=ROOT, check=True)
    with (RUNS/'.client-queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for profile in ['r7p5', 'r16']:
            verify_live(cfg)
            schedule = RUNS/'dev-pressure-v1'/profile
            run = RUNS/f'{label}-raw-{profile}-pressure-01'
            if not run.exists():
                snapshot_tunnel(directory, profile+'-before')
                try:
                    subprocess.run([sys.executable, 'client/window_round.py', schedule, run,
                                    '--workload', 'development'], cwd=ROOT, check=True)
                finally:
                    snapshot_tunnel(directory, profile+'-after')
            log = RUNS/gateway/'routes.jsonl'
            subprocess.run([sys.executable, 'eval/resume_window.py', schedule, run, log, *services],
                           cwd=ROOT, check=True)
            data = json.loads((run/'engine/score.json').read_bytes())
            if not data['drain_confirmed']:
                raise RuntimeError(f'unconfirmed drain for {run.name}')
            delivery = subprocess.check_output([sys.executable, 'eval/gateway_delivery.py', run/'replay',
                                                run/'engine', log], cwd=ROOT)
            (run/'engine/gateway-delivery.json').write_bytes(delivery)
            print(run.name, {key:data[key] for key in ('planned', 'success', 'passes', 'send_valid',
                                                        'matched_engine')}, flush=True)
    relative_rates(cfg, label, gateway)
    stop(directory)
    (directory/'recovered').touch()


def execute(slot):
    if slot == 'fd-retest':
        retest_high_load('A2-fd')
        retest_high_load('S1-fd')
        return
    if slot.startswith("B4"):
        cfg = config("B4-protocol/start.json")
        gateway = cfg["run_id"]+"-gateway"
        if slot == "B4-compare":
            start(cfg)
            phase(cfg, "B4-static", "compare", gateway)
            change(cfg, gateway, BACKLOG, "backlog")
            phase(cfg, "B4-backlog", "compare", BACKLOG)
            return
        if not (RUNS/"B4-backlog-compare-queue-01/last-sample.json").is_file():
            raise RuntimeError("finish both B4 comparisons before choosing a capacity run")
        gateway = BACKLOG
        if slot == "B4-static":
            change(cfg, BACKLOG, STATIC, "static")
            gateway = STATIC
        phase(cfg, slot, "capacity", gateway)
        relative_rates(cfg, slot, gateway)
        stop(RUNS/cfg["run_id"], gateway)
        (RUNS/cfg['run_id']/'recovered').touch()
        return

    control = config("S2-ep6-protocol/control.json")
    limited = config("S2-ep6-protocol/limited.json")
    directory = RUNS/control["run_id"]
    if slot == "S2-compare":
        if not (directory/"recovered").is_file():
            start(control)
            compare_scheduler(control, "S2-main1024")
            stop(directory)
            (directory/"recovered").touch()
        start(limited)
        compare_scheduler(limited, "S2-main64")
        return
    if not (RUNS/"S2-main64-compare-queue-01/last-sample.json").is_file():
        raise RuntimeError("missing S2 comparison receipt")
    if slot == "S2-stop":
        stop(RUNS/limited["run_id"])
    else:
        phase(limited, "S2-main64", slot.removeprefix("S2-"), limited["run_id"]+"-gateway")
        if slot == 'S2-capacity':
            relative_rates(limited, 'S2-main64', limited['run_id']+'-gateway')


def collect_phase(label, kind):
    queue = RUNS/f'{label}-{kind}-queue-01'
    if not (queue/'scored.json').exists():
        subprocess.run([sys.executable, 'eval/layout_evidence.py', queue], cwd=ROOT, check=True)
    if not json.loads((queue/'scored.json').read_bytes())['all_replicas_served']:
        raise ValueError(f'missing traffic on a replica in {queue.name}')


def compare_layouts(name, labels):
    for label in labels:
        collect_phase(label, 'compare')
    out = RUNS/f'{name}-compare-01'
    if not (out/'summary.csv').exists():
        subprocess.run([sys.executable, 'eval/layout_pair.py', name, 'compare', out], cwd=ROOT, check=True)
    return out


def choose_b4(out):
    quality = json.loads((out/'quality-paired.json').read_bytes())
    if not quality['paired_complete'] or quality['complete_paired_questions'] != 33:
        raise ValueError('B4 paired validation QA missing')
    evidence = {}
    for tag in ['B4-static', 'B4-backlog']:
        s = config(f'{tag}-validation-01-validation-mixed/engine/score.json')
        if not s['send_valid'] or not s['matched_engine'] or s['planned'] != 96:
            raise ValueError(f'incomplete B4 validation for {tag}')
        evidence[tag] = {k:s[k] for k in ['manifest_sha256', 'passes', 'p95_of_request_chunk_p95_us']}
    if len({s['manifest_sha256'] for s in evidence.values()}) != 1:
        raise ValueError('B4 validation schedules differ')
    eligible = ['B4-static']
    if quality['within_point_tolerances']:
        eligible.append('B4-backlog')
    def ranking(tag):
        item = evidence[tag]
        gap = item['p95_of_request_chunk_p95_us']
        return -item['passes'], gap if gap is not None else float('inf'), tag != 'B4-static'
    chosen = min(eligible, key=ranking)
    result = dict(chosen=chosen, eligible=eligible, validation=evidence,
                  delta_f1_points=quality['delta_f1_points'], delta_nll=quality['delta_nll_nat_per_token'])
    dest = out/'capacity-choice.json'
    if dest.exists() and json.loads(dest.read_bytes()) != result:
        raise ValueError('the previous B4 selection differs')
    dest.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)
    return chosen


def compare_s2_budget(out):
    with (out/'main-budget-steps.csv').open(encoding='utf-8-sig') as stream:
        steps = [row for row in csv.DictReader(stream) if row['profile'] == 'r7p5']
    scores = []
    for limit in (1024, 64):
        tag = f'S2-main{limit}'
        ranks = [s for s in steps if s['variant'] == tag and int(s['budget']) == limit]
        score = config(f'{tag}-raw-r7p5-pressure-01/engine/score.json')
        if (len({s['pid'] for s in ranks}) != 6 or score['planned'] != 450
                or not score['send_valid'] or not score['matched_engine'] or not score['drain_confirmed']):
            raise ValueError(f'incomplete comparison at 7.5 requests/s for {tag}')
        scores.append(dict(tag=tag, manifest=score['manifest_sha256'], passes=score['passes'],
                           first_us=score['short_p95_ttft_us'],
                           coverage=score['progress']['fraction_at_or_above']['64'],
                           slices=sum(int(s['short_partial_first_slices']) for s in ranks),
                           resumed=sum(int(s['resumed_prefills']) for s in ranks)))
    base, candidate = scores
    if base['manifest'] != candidate['manifest']:
        raise ValueError('7.5 requests/s traffic differs')
    checks = dict(hit=candidate['slices'] > 0 and candidate['resumed'] > 0,
                  improved=candidate['passes'] > base['passes'],
                  coverage=candidate['coverage'] >= min(.9, base['coverage']),
                  ttft=candidate['first_us'] is not None and (candidate['first_us'] <= 2_000_000 or
                        (base['first_us'] is not None and candidate['first_us'] < base['first_us'])))
    return dict(scores=scores, checks=checks, validate=all(checks.values()))


def compare_s2_validation(out):
    qa = RUNS/'validation-input-v1/qa-all.jsonl'
    qa_sha = hashlib.sha256(qa.read_bytes()).hexdigest()
    prefixes = ['S1-backlog-validation-02', 'S2-main64-validation-01']
    quality = [RUNS/f'{name}-validation-quality' for name in prefixes]
    if any(json.loads((path/'client-meta.json').read_bytes())['manifest_sha256'] != qa_sha for path in quality):
        raise ValueError('QA input identity changed')
    base, candidate = quality
    result = json.loads(subprocess.check_output([
        sys.executable, 'eval/quality.py', qa, candidate/'client.jsonl', '--nll', candidate/'nll.jsonl',
        '--base', base/'quality-rows.jsonl', '--rows', out/'validation-paired-rows.jsonl'], cwd=ROOT))
    (out/'validation-quality.json').write_text(json.dumps(result, indent=2)+'\n')
    if not result['paired_complete'] or result['complete_paired_questions'] != 33:
        raise ValueError('incomplete S2 validation quality pair')
    scores = [config(f'{tag}-validation-mixed/engine/score.json') for tag in prefixes]
    if (len({s['manifest_sha256'] for s in scores}) != 1 or
            any(s['planned'] != 96 or not s['send_valid'] or not s['matched_engine'] for s in scores)):
        raise ValueError('incomplete or unmatched S2 validation mixed pair')
    def rank(s):
        gap = s['p95_of_request_chunk_p95_us']
        return -s['passes'], gap if gap is not None else float('inf')
    return dict(runs=prefixes, passes=[s['passes'] for s in scores],
                gap_us=[s['p95_of_request_chunk_p95_us'] for s in scores],
                f1_delta=result['delta_f1_points'], nll_delta=result['delta_nll_nat_per_token'],
                selected=result['within_point_tolerances'] and rank(scores[1]) < rank(scores[0]))


def after_s2():
    out = RUNS/'S2-ep6-compare-01'
    receipt = out/'development-choice.json'
    if not receipt.exists():
        limited = config('S2-ep6-protocol/limited.json')
        verify_live(limited)
        decision = compare_s2_budget(out)
        print(json.dumps(decision), flush=True)
        if decision['validate']:
            execute('S2-validation')
            collect_phase('S2-main64', 'validation')
            decision['validation'] = compare_s2_validation(out)
            if decision['validation']['selected']:
                execute('S2-capacity')
                collect_phase('S2-main64', 'capacity')
        decision['chosen'] = 'S2-main64' if decision.get('validation', {}).get('selected') else 'S1-backlog'
        tmp = receipt.with_suffix('.tmp')
        tmp.write_text(json.dumps(decision, indent=2)+'\n')
        tmp.replace(receipt)
        print(json.dumps(decision), flush=True)
    if not (out/'stopped').exists():
        subprocess.run([sys.executable, 'ops/route_pair.py', '--run'], cwd=ROOT, check=True)
        calibration = RUNS/'WSL-transport-pair-01'
        if not calibration.exists():
            # This synthetic transport check never participates in model selection.
            status = subprocess.run([sys.executable, 'ops/sse_transport_pair.py', '--run', calibration], cwd=ROOT)
            print(f'Transport calibration exit={status.returncode}', flush=True)
        execute('S2-stop')
        (out/'stopped').touch()
    for trial in (1, 2):
        folder = RUNS/f'S1-paced-diagnostic-{trial:02d}'
        if not folder.exists():
            subprocess.run([sys.executable, 'ops/admission_pair.py', str(trial)], cwd=ROOT, check=True)
        completed = subprocess.run([sys.executable, 'analysis/admission_effect.py', '--trial', str(trial)], cwd=ROOT)
        if completed.returncode == 0:
            subprocess.run([sys.executable, 'ops/transport_mode.py', '--activate'], cwd=ROOT, check=True)
            subprocess.run([sys.executable, 'ops/s2_recheck.py'], cwd=ROOT, check=True)
            return
    raise RuntimeError('both arrival-control diagnostics require review')


def after_hw0():
    handoff = RUNS/'HW0-refresh-01-handoff'
    print(f'Waiting for {handoff.name} from the dedicated hardware job', flush=True)
    while not (handoff/'complete').is_file() or not (handoff/'complete').stat().st_size:
        time.sleep(10)
    if ((RUNS/'ep-sequence-01/A0.drained').read_text().strip() != 'A0-ep8-graph-01'
            or (RUNS/'HW0-refresh-01/exit').read_text().strip() != '0'):
        raise ValueError('invalid EP8 or HW0 handoff')
    stopped = handoff/'G16-stopped'
    if not stopped.exists():
        with (RUNS/'.client-queue.lock').open('a') as client, (RUNS/'.network-io.lock').open('a') as link:
            fcntl.flock(client, fcntl.LOCK_EX)
            fcntl.flock(link, fcntl.LOCK_EX)
            if (RUNS/'.timing-active').exists():
                raise RuntimeError('active timing marker after HW0')
            until_free()
            remote(f'cd {GATE} && bash ops/stop-gateway.sh G16-solo-native')
            stopped.touch()
    execute('fd-retest')
    b4 = RUNS/config('B4-protocol/start.json')['run_id']
    if not (RUNS/'B4-backlog-compare-queue-01/last-sample.json').exists():
        execute('B4-compare')
    comparison = compare_layouts('B4', ['B4-static', 'B4-backlog'])
    winner = choose_b4(comparison)
    if not (b4/'recovered').is_file():
        execute(winner)
    collect_phase(winner, 'capacity')
    execute('S2-compare')
    compare_layouts('S2-ep6', ['S2-main1024', 'S2-main64'])
    print('S2 main comparison ready for review with cap64 still running', flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("slot", choices=["after-hw0", "after-s2", "fd-retest", "B4-compare", "B4-static", "B4-backlog", "S2-compare",
                                       "S2-validation", "S2-capacity", "S2-stop"])
    args = cli.parse_args()
    if Path.cwd() != ROOT or (args.slot not in ('after-hw0', 'after-s2') and (RUNS/".timing-active").exists()):
        cli.error("run from the package root between timing windows")
    with (RUNS/".dev-layouts.lock").open("a") as lock:
        flags = fcntl.LOCK_EX if args.slot == 'after-s2' else fcntl.LOCK_EX | fcntl.LOCK_NB
        fcntl.flock(lock, flags)
        if args.slot == 'after-hw0':
            after_hw0()
        elif args.slot == 'after-s2':
            if not (RUNS/'S2-ep6-compare-01/main-budget-steps.csv').is_file() or (RUNS/'.timing-active').exists():
                raise RuntimeError('missing main scheduler comparison or active timing window')
            after_s2()
        else:
            execute(args.slot)
