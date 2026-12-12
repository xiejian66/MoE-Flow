"""Summarize one PP scheduler replay using its own monotonic step timestamps."""
import argparse
from collections import Counter, defaultdict
import json
from math import ceil
from pathlib import Path

from fit_costs import bucket


def quantile(values, q):
    ordered = sorted(values)
    return ordered[ceil(q * len(ordered)) - 1] if ordered else None


def audit(log, costs, window):
    qualified = {(r["decode_max"], bucket(r["prefill_max"])): r["p95_us"]
                 for r in costs if r["samples"] >= 8}
    counts = Counter()
    limits = Counter()
    costs_us, cpu_us, error_us, gaps_us, long_ages_us = [], [], [], [], []
    long_prompts = defaultdict(list)
    for line in log:
        row = json.loads(line)
        start, end = row["start_us"], row["end_us"]
        if window and not (window[0] <= start <= end <= window[1]):
            continue
        cost = end - start
        costs_us.append(cost)
        cpu_us.append(row["scheduler_us"])
        counts[row["decision"]] += 1
        if row.get("oldest_observed_long_id") is not None:
            long_ages_us.append(row["oldest_observed_long_us"])
        if row["budget"] is not None:
            limits[row["budget"]] += 1
            if row["prefill_rows"] > row["budget"]:
                raise ValueError("scheduled prompt rows exceeded the recorded budget")
        predicted = qualified.get((bucket(row["active_decoders"]), bucket(row["prefill_rows"])))
        if predicted is not None:
            error_us.append(cost - predicted)
        if row["active_decoders"] and row["prefill_rows"]:
            gaps_us.append(cost - row["available_us"])
        for rid, prior, rows, total in row["prompt_progress"]:
            if total > 2048:
                long_prompts[rid].append((start, prior, rows, total))
    progress = {}
    for rid, events in sorted(long_prompts.items()):
        events.sort()
        waits = [cur[0] - prev[0] for prev, cur in zip(events, events[1:])]
        progress[rid] = dict(prompt_tokens=events[0][3], observed_slices=len(events),
                             first_observed_offset=events[0][1],
                             furthest_end_offset=max(e[1] + e[2] for e in events),
                             max_between_slice_starts_us=max(waits, default=None))
    return dict(fully_contained_steps=len(costs_us), decision_counts=dict(counts),
                chosen_prefill_row_limits=dict(sorted(limits.items())),
                schedule_cpu_p50_us=quantile(cpu_us, .5), schedule_cpu_p95_us=quantile(cpu_us, .95),
                schedule_to_update_p95_us=quantile(costs_us, .95),
                steps_with_exact_calibrated_shape=len(error_us),
                observed_minus_calibrated_p95_median_us=quantile(error_us, .5),
                observed_minus_calibrated_p95_p95_us=quantile(error_us, .95),
                over_calibrated_p95_steps=sum(e > 0 for e in error_us),
                mixed_steps_with_active_decoders=len(gaps_us),
                mixed_steps_exceeding_available_slack=sum(e > 0 for e in gaps_us),
                max_age_since_long_prompt_progress_us=max(long_ages_us, default=None),
                long_prefill_progress=progress)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("budget_log", type=Path)
    cli.add_argument("--costs", type=Path)
    cli.add_argument("--score", type=Path, help="isolated score.json with server clock boundaries")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    bounds = None
    if args.score:
        score = json.loads(args.score.read_text())
        bounds = [score["server_start_us"], score["server_stop_us"]]
    table = json.loads(args.costs.read_text()) if args.costs else []
    with args.budget_log.open() as src:
        result = audit(src, table, bounds)
    result.update(source=str(args.budget_log), server_window_us=bounds,
                  cost_table=str(args.costs) if args.costs else None,
                  cost_definition="scheduler ingress through update callback, including in-flight PP time",
                  slack_definition="scheduler estimate from most recent committed decode timestamps")
    with args.out.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
