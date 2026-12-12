"""Calculate time-weighted progress of distinct live streaming requests from server token events."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def coverage(records, start_us, stop_us, recent_us, levels):
    if start_us >= stop_us or recent_us <= 0 or any(level < 1 for level in levels):
        raise ValueError("window length, progress interval and levels must be positive")
    changes = Counter()
    seen = set()

    def record_interval(left, right):
        left, right = max(left, start_us), min(right, stop_us)
        if left < right:
            changes[left] += 1
            changes[right] -= 1

    for request in records:
        rid = request["request_id"]
        if rid in seen:
            raise ValueError(f"duplicated request_id: {rid}")
        seen.add(rid)
        times = request["token_times_us"]
        end = request["server_end_us"]
        if not isinstance(end, int) or any(not isinstance(t,int) for t in times):
            raise ValueError(f"expected monotonic integer microseconds: {rid}")
        if times and (end < times[-1] or any(a>b for a,b in zip(times,times[1:]))):
            raise ValueError(f"token/end timestamps out of order: {rid}")
        # The initial output can come from prefill. Count only subsequent committed tokens.
        left = right = None
        for t in times[1:]:
            if t >= stop_us or t >= end:
                break
            until = min(t + recent_us, end)
            if right is None or t > right:
                if right is not None:
                    record_interval(left,right)
                left, right = t, until
            else:
                right = max(right,until)
        if right is not None:
            record_interval(left,right)

    changes[start_us] += 0
    changes[stop_us] += 0
    previous = start_us
    active = 0
    durations = Counter()
    for t, delta in sorted(changes.items()):
        if t > previous:
            durations[active] += t - previous
        active += delta
        previous = t
    span = stop_us - start_us
    assert active == 0 and sum(durations.values()) == span
    return {"window_us":span, "progress_interval_us":recent_us,
            "mean_progressing":sum(n*elapsed for n,elapsed in durations.items())/span,
            "peak_progressing":max(durations),
            "fraction_at_or_above":{str(k):sum(t for n,t in durations.items() if n>=k)/span
                                    for k in levels},
            "duration_us_by_progressing_count":dict(sorted(durations.items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--start-us", type=int, required=True)
    parser.add_argument("--stop-us", type=int, required=True)
    parser.add_argument("--recent-us", type=int, default=100_000)
    parser.add_argument("--levels", type=int, nargs="+", default=[32,64,128,256])
    args = parser.parse_args()
    with args.jsonl.open(encoding="utf-8") as f:
        result = coverage((json.loads(line) for line in f if line.strip()),args.start_us,
                          args.stop_us,args.recent_us,args.levels)
    json.dump(result,sys.stdout,indent=2)
    print()


if __name__ == "__main__":
    main()
