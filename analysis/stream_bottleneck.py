"""Offline audit of server token gaps and first-token coincidences in five pressure runs."""
import argparse
import csv
import json
import math
import sys
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "moe-ep-topology-study/high-concurrency"))
from measure_decode_progress import coverage

RUNS = [f"{name}-k{k}-pressure-01"
        for name in ("S1-backlog-cap-raw", "A2-graph-raw", "A3-simple-raw")
        for k in ((128, 256) if name != "A3-simple-raw" else (128,))]
LIMIT = 100_000


def load(directory, name):
    with (directory / f"{name}.jsonl").open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def keyed(rows):
    data = {x["request_id"]:x for x in rows}
    if len(data) != len(rows):
        raise ValueError("duplicate request ID")
    return data


def p95(values):
    return sorted(values)[math.ceil(len(values)*.95)-1] if values else None


def by_role(role, rows, events, steps, lo, hi):
    """ITL uses all streams. Request pass/fail counts use only planned arrivals."""
    tokens = {rid:e["token_times_us"] for rid,e in events.items()}
    first = sorted(ts[0] for ts in tokens.values())
    pp = role == "aux"
    sched = sorted(steps, key=lambda r:r["server_us"])
    if pp:
        # Check the ordered match over the complete trace, before filtering the window.
        emitted = Counter(t for ts in tokens.values() for t in ts)
        commits = sorted(emitted)
        positions = {t:i for i,t in enumerate(commits)}
        starts = Counter(first)
        prompts = Counter()
        for e in events.values():
            prompts[e["token_times_us"][0]] += e["prompt_tokens"]
        assert len({s["pid"] for s in sched}) == 1
        assert all(b["step"] == a["step"]+1 for a,b in zip(sched,sched[1:]))
        for t,s in zip(commits,sched,strict=True):
            assert emitted[t] == s["scheduled_requests"]
            assert emitted[t]-starts[t] == s["decode_rows"]
            assert prompts[t] == s["prefill_rows"]
    gaps = [[],[],[]]
    consecutive = []
    slow_ends = set()
    close_500 = slow_by_previous = 0
    cross_window = set()
    for rid, times in tokens.items():
        for a,b in zip(times,times[1:]):
            if not lo <= a <= b < hi:
                continue
            if rid not in rows:
                cross_window.add(rid)
            gap = b-a
            if pp:
                assert positions[b]-positions[a] == 2
                n = bisect_right(first,b)-bisect_right(first,a)
                mid = commits[positions[b]-1]
                assert starts[mid]+starts[b] == n
                if starts[mid] == starts[b] == 1:
                    consecutive.append(gap)
            else:
                n = bisect_right(first,b+1000)-bisect_left(first,b-1000)
                if gap > LIMIT:
                    close_500 += bisect_right(first,b+500) > bisect_left(first,b-500)
                    slow_by_previous += bisect_right(first,a+1000) > bisect_left(first,a-1000)
            gaps[min(n,2)].append(gap)
            if gap > LIMIT:
                slow_ends.add(b)
    measured = list(rows.values())
    for r in measured:
        ts = tokens[r["request_id"]]
        assert p95([b-a for a,b in zip(ts,ts[1:])]) == r["server_itl_p95_us"]
        assert r["stream_ok"] == (r["client_chunk_p95_us"]<=LIMIT)
        assert r["passes"] == (r["status"]=="success" and r["ttft_ok"] and r["stream_ok"])
    window = [s for s in sched if lo<=s["server_us"]<hi]
    pre = [s for s in window if s["prefill_rows"]]
    counts = dict(requests=len(rows), passed=sum(r["passes"] for r in measured),
                  prompts_127=sum(r["input_tokens"]==127 for r in measured),
                  prompts_128=sum(r["input_tokens"]==128 for r in measured),
                  ttft_failed=sum(not r["ttft_ok"] for r in measured),
                  visible_gap_failed=sum(not r["stream_ok"] for r in measured),
                  server_gap_failed=sum(r["server_itl_p95_us"]>LIMIT for r in measured),
                  server_gap_ok_visible_failed=sum(r["server_itl_p95_us"]<=LIMIT and not r["stream_ok"] for r in measured),
                  extra_streams_with_in_window_itl=len(cross_window),
                  n_itl=sum(map(len,gaps)), slow_itl=sum(g>LIMIT for group in gaps for g in group),
                  distinct_slow_end_us=len(slow_ends), slow_end_near_first_500us="" if pp else close_500,
                  slow_previous_near_first_1000us="" if pp else slow_by_previous,
                  all_scheduler_records=len(sched), pp_verified_commit_groups=len(commits) if pp else "",
                  pp_verified_two_step_itl=sum(map(len,gaps)) if pp else "",
                  window_scheduler_records=len(window), window_prefill_records=len(pre),
                  window_mixed_records=sum(s["decode_rows"]>0 for s in pre),
                  window_prefill_histogram=json.dumps(dict(sorted(Counter(s["prefill_rows"] for s in pre).items()))))
    groups = list(zip(("0","1","2+"),gaps))
    if pp:
        groups.append(("1+1 subset of 2+",consecutive))
    return counts, [dict(rule="first in (prev, end]" if pp else "first within +/-1000us of end",
                         first_tokens=key, slow_gt_100ms=sum(g>LIMIT for g in values), n=len(values),
                         fraction_gt_100ms=sum(g>LIMIT for g in values)/len(values) if values else "",
                         itl_p95_us=p95(values)) for key,values in groups]


def audit(run):
    engine = ROOT / "runs" / run / "engine"
    s = json.loads((engine/"score.json").read_bytes())
    lo,hi = s["server_start_us"],s["server_stop_us"]
    left,right = s["start_edge"],s["stop_edge"]
    routes = keyed(load(engine,"routes"))
    requests = keyed(load(engine,"per-request"))
    events = keyed(load(engine,"tokens"))
    steps = load(engine,"steps")
    assert requests.keys() <= routes.keys() == events.keys()
    assert sum(r["passes"] for r in requests.values()) == s["passes"]
    assert len(requests) == s["planned"] == s["success"]
    assert all(len(e["token_times_us"]) == len(e["token_ids"]) == 256 for e in events.values())
    assert all(e["prompt_tokens"] == routes[rid]["input_tokens"] in (127,128) for rid,e in events.items())
    assert all(events[rid]["prompt_tokens"] == r["input_tokens"] for rid,r in requests.items())
    assert s["send_valid"] and s["window_duration_s"] == 60
    point = coverage(events.values(),lo,hi,LIMIT,[64])["fraction_at_or_above"]["64"]
    inner = coverage(events.values(),left["upper_us"],right["lower_us"],LIMIT,[64])
    lower = inner["fraction_at_or_above"]["64"]*inner["window_us"]/(right["upper_us"]-left["lower_us"])
    assert math.isclose(point,s["progress"]["fraction_at_or_above"]["64"])
    assert math.isclose(lower,s["guaranteed_coverage_lower_bound"]["64"])
    common = dict(run=run,rps=int(len(requests)/s["window_duration_s"]))
    summary,groups = [],[]
    for role,replica in (("main","ep6"),("aux","pp2"),("ep7","ep7")):
        ids = [k for k,v in routes.items() if v["replica"] == role]
        if not ids:
            continue
        detail,by_count = by_role(role,{k:requests[k] for k in ids if k in requests},
                                  {k:events[k] for k in ids},
                                  [x for x in steps if x["replica"]==replica],lo,hi)
        summary.append(dict(**common,replica=replica,**detail,host_planned=len(requests),host_passed=s["passes"],
                            host_k64_coverage=point,host_k64_lower=lower,
                            server_start_us=lo,server_stop_us=hi,manifest_sha256=s["manifest_sha256"]))
        groups.extend(dict(**common,replica=replica,**row) for row in by_count)
    assert sum(row["requests"] for row in summary) == s["planned"]
    return summary,groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"runs/stream-bottleneck-01")
    out = parser.parse_args().out
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    summary,groups = [],[]
    for run in RUNS:
        stats,details = audit(run)
        summary.extend(stats)
        groups.extend(details)
    for rate in (5,10):
        assert len({r["manifest_sha256"] for r in summary if r["rps"]==rate}) == 1
    out.mkdir(exist_ok=True,parents=True)
    for name,rows in (("summary",summary),("groups",groups)):
        with (out/f"{name}.csv").open("w",encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Verified {len(RUNS)} runs, {len(summary)} replica cohorts and {len(groups)} ITL groups.")


if __name__=="__main__":
    main()
