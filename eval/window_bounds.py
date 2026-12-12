"""Conservative throughput bounds using the earliest and latest allowed server-window edges."""
import argparse
from bisect import bisect_left
import json
from pathlib import Path
from score import rows_from


def queue_bounds(start, stop, queue, offered_rate):
    """Bound both queue-growth criteria for every clock-compatible integer window."""
    left_min, left_max = start["lower_us"], start["upper_us"]
    right_min, right_max = stop["lower_us"], stop["upper_us"]
    if right_min - left_max < 120_000_000:
        return {"certified_stable": None, "reason": "minimum window below 120 seconds"}
    rows = sorted((r for r in queue if left_min <= r["at_us"] < right_max), key=lambda r: r["at_us"])
    times = [r["at_us"] for r in rows]
    if any(a==b for a,b in zip(times,times[1:])):
        return {"certified_stable": None, "reason": "queue samples share a server timestamp"}
    boundaries = [left_min, *times, right_max]
    if len(rows) < 2 or max(b-a for a,b in zip(boundaries, boundaries[1:])) > 2_000_000:
        return {"certified_stable": None, "reason": "outer window has a sampling gap over 2 seconds"}
    cumulative = [0.0]
    for row in rows:
        cumulative.append(cumulative[-1] + row["waiting"])

    def minute_average_bounds(lo, hi):
        minute = 60_000_000
        # For [t,t+minute), a sample enters or leaves just after the crossing.
        events = {lo, hi}
        for t in times:
            events.update(x for x in (t+1, t-minute+1) if lo < x < hi)
        means = []
        for t in events:
            i, j = bisect_left(times, t), bisect_left(times, t + minute)
            means.append((cumulative[j] - cumulative[i]) / (j-i))
        return min(means), max(means)

    first_min, first_max = minute_average_bounds(left_min, left_max)
    last_min, last_max = minute_average_bounds(right_min-60_000_000, right_max-60_000_000)

    def nearest_index(t):
        i = bisect_left(times, t)
        return min((j for j in (i-1, i) if 0 <= j < len(times)), key=lambda j: abs(times[j]-t))

    mid_first = nearest_index((left_min + right_min)//2)
    mid_last = nearest_index((left_max + right_max)//2)
    mid_samples = [r["outstanding"] for r in rows[mid_first:mid_last+1]]
    tail_first = bisect_left(times, right_min)-1
    tail_last = bisect_left(times, right_max)-1
    tail_samples = [r["outstanding"] for r in rows[tail_first:tail_last+1]]
    delta = last_max - first_min
    growth = max(tail_samples) - min(mid_samples)
    delta_min = last_min - first_max
    growth_min = min(tail_samples) - max(mid_samples)
    tolerance = max(1, offered_rate)
    return {"certified_stable": delta <= tolerance and growth <= tolerance, "tolerance": tolerance,
            "certified_unstable": delta_min > tolerance or growth_min > tolerance,
            "mean_waiting_growth_lower_bound":delta_min,"second_half_outstanding_growth_lower_bound":growth_min,
            "mean_waiting_growth_upper_bound": delta, "second_half_outstanding_growth_upper_bound": growth}


def bounds(start,stop,tokens):
    inner_start,inner_stop=start["upper_us"],stop["lower_us"]
    outer_start,outer_stop=start["lower_us"],stop["upper_us"]
    inner_us=max(0,inner_stop-inner_start)
    outer_us=outer_stop-outer_start
    if outer_us<=0:
        raise ValueError("invalid server-window edge bounds")
    inner_tokens=outer_tokens=0
    for row in tokens:
        for t in row["token_times_us"]:
            inner_tokens+=inner_start<=t<inner_stop
            outer_tokens+=outer_start<=t<outer_stop
    return dict(server_window_duration_bounds_s=[inner_us/1e6,outer_us/1e6],
                output_tokens_bounds=[inner_tokens,outer_tokens],
                output_rate_bounds_tps=[inner_tokens*1e6/outer_us,outer_tokens*1e6/inner_us if inner_us else None])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine",type=Path)
    a=p.parse_args()
    s=json.loads((a.engine/"score.json").read_text())
    print(json.dumps(bounds(s["start_edge"],s["stop_edge"],rows_from(a.engine/"tokens.jsonl")),indent=2))
