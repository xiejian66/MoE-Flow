"""Compare each frozen arrival list within its interleaved round."""
import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

if __package__:
    from .admission_effect import compare, request_metrics
else:
    from admission_effect import compare, request_metrics
from score import index, load


METRICS = (
    "goodput_rps", "p95_tpot_us", "p95_of_request_itl_p95_us",
    "p95_of_request_chunk_p95_us", "short_p95_ttft_us", "long_p95_ttft_us",
    "output_tokens_s", "pass_ratio",
)


def table(path, columns, rows):
    with path.open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def requests(folder, plan, score):
    clients = index(load(folder/'per-request.jsonl'))
    first = round(score['window_start_s'] * 1e6)
    end = first + round(score['window_duration_s'] * 1e6)
    measured = {rid: spec for rid, spec in plan.items() if first <= spec['arrival_offset_us'] < end}
    if clients.keys() != measured.keys() or len(measured) != score['planned']:
        raise ValueError(f'wrong measured request set in {folder}')
    routes = index(load(folder/'routes.jsonl'))
    tokens = index(load(folder/'tokens.jsonl'))
    rows = request_metrics(measured, routes, tokens, clients)
    if sum(row['wsl_pass'] for row in rows.values()) != score['passes']:
        raise ValueError(f'client pass count mismatch in {folder}')
    return rows


def component_pairs(batch, contract, selected):
    """Keep each direct comparison within a single round and arrival list."""
    output = []
    for phase, rate, idx in sorted({key[:3] for key in selected}):
        runs = {key[-1]: value for key, value in selected.items() if key[:3] == (phase, rate, idx)}
        primary = phase == 'primary'
        manifest = contract['manifests' if primary else 'challenge_manifests'][idx-1]
        source = batch.parent.parent/manifest['path']
        if hashlib.sha256(source.read_bytes()).hexdigest() != manifest['sha256']:
            raise ValueError(f'changed arrival manifest: {source}')
        plan = index(load(source))
        rows = {label: requests(batch.parent/rid/'assembled', plan, score)
                for label, (rid, score) in runs.items()}
        pairs = contract['component_controls'].items() if primary else [('B','A2'),('B','B4')]
        for child, parent in pairs:
            if child not in runs or parent not in runs:
                continue  # BF16 is a quality-only parent. Partial batches can be inspected too.
            before, after = rows[parent], rows[child]
            if before.keys() != after.keys():
                raise ValueError(f'different arrival sets for {parent} and {child}')
            for metric in ('wsl_pass', 'internal_ok'):
                changes = compare(before, after, metric)
                for route, counts in changes.items():
                    output.append(dict(phase=phase, offered_rps=rate, round=idx, parent=parent, child=child,
                                       parent_run=runs[parent][0], child_run=runs[child][0],
                                       metric=metric, route=route, **counts, net=counts['gained']-counts['lost']))
    table(batch/'component-pairs.csv', ['phase','offered_rps','round','parent','child','parent_run',
          'child_run','metric','route','total','gained','lost','net'], output)


def main(args):
    batch = args.batch
    contract = json.loads((batch / "contract.json").read_bytes())
    selected = {}
    attempts = []
    for line in (batch / "results.jsonl").read_text(encoding="utf8").splitlines():
        entry = json.loads(line)
        phase = entry.get("phase", "primary")
        schedule = contract["manifests" if phase == "primary" else "challenge_manifests"]
        idx, label = entry["round"], entry["label"]
        manifest = schedule[idx - 1]
        rate = manifest["offered_rps"]
        key = (phase, rate, idx, label)
        if entry["manifest_sha256"] != manifest["sha256"]:
            raise ValueError(f"unexpected manifest for {key}")
        rid = entry["run_id"]
        scorefile = batch.parent / rid / "assembled/score.json"
        row = dict(phase=phase, offered_rps=rate, round=idx, label=label, run_id=rid,
                   error=entry.get("error"), manifest_sha256=manifest["sha256"])
        if scorefile.exists():
            score = json.loads(scorefile.read_bytes())
            if score["manifest_sha256"] != manifest["sha256"]:
                raise ValueError(f"score and frozen manifest differ for {rid}")
            for field in ("send_valid","matched_engine","planned","success","passes","goodput_rps",
                          "output_tokens_s","drain_confirmed"):
                row[field] = score.get(field)
            row["accepted_levels"] = json.dumps(score["accepted_levels"])
            # Older development windows predate the clock-bound diagnostics.
            if score.get('workload') == 'formal' or 'queue_edge_bounds' in score:
                row["queue_certified_stable"] = score["queue_edge_bounds"]["certified_stable"]
                row["min_server_window_s"] = score["server_window_duration_bounds_s"][0]
                row.update({f"coverage_ge_{k}_lower": value for k, value in
                            score["guaranteed_coverage_lower_bound"].items()})
            if entry.get("send_valid") and entry.get("matched_engine"):
                if key in selected:
                    raise ValueError(f"multiple valid repetitions of {key}")
                selected[key] = (rid, score)
        attempts.append(row)
    table(batch / "attempts.csv", [
        "phase","offered_rps","round","label","run_id","manifest_sha256","error","send_valid",
        "matched_engine","planned","success","passes","goodput_rps","output_tokens_s","drain_confirmed",
        "queue_certified_stable","min_server_window_s",*(f"coverage_ge_{k}_lower" for k in (8,16,32,64,128,256)),
        "accepted_levels",
    ], attempts)

    pairs = []
    groups = defaultdict(list)
    for (phase, rate, idx, label), (control_id, control) in selected.items():
        if label == "B":
            continue
        candidate = selected.get((phase, rate, idx, "B"))
        if candidate is None:
            continue
        candidate_id, result = candidate
        for metric in METRICS:
            if result[metric] is None or control[metric] is None:
                continue
            delta = result[metric] - control[metric]
            pairs.append(dict(phase=phase, offered_rps=rate, round=idx, control=label,
                              control_run=control_id, candidate_run=candidate_id, metric=metric,
                              control_value=control[metric], candidate_value=result[metric], difference=delta))
            groups[phase, rate, label, metric].append(delta)
    table(batch / "paired-differences.csv", [
        "phase","offered_rps","round","control","control_run","candidate_run","metric","control_value",
        "candidate_value","difference",
    ], pairs)
    summaries = [dict(phase=phase, offered_rps=rate, control=label, metric=metric, paired_rounds=len(ds),
                      mean_difference=statistics.mean(ds), min_difference=min(ds), max_difference=max(ds))
                 for (phase, rate, label, metric), ds in groups.items()]
    table(batch / "paired-summary.csv", [
        "phase","offered_rps","control","metric","paired_rounds","mean_difference","min_difference",
        "max_difference",
    ], summaries)
    if contract.get('component_controls'):
        component_pairs(batch, contract, selected)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch", type=Path)
    main(cli.parse_args())
