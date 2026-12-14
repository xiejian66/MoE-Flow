"""Cross-check B1-P with the independent engine/moe_events.py step log."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from .policy import CHUNKS, SCHEMA, SCHEDULER, bin_end, shape


def p95(samples):
    return sorted(samples)[math.ceil(len(samples) * .95) - 1] if samples else None


def _check_step(row, native, seq):
    if (row["kind"] != "step" or row["step"] != seq or native["step"] != seq
            or native["replica"] != "ep6"
            or any(row[k] != native[k] for k in ("prefill_rows", "decode_rows", "preemptions"))
            or not row["start_us"] <= native["server_us"] <= row["end_us"]):
        raise ValueError(f"native step or timing mismatch at {seq}")
    progress = row["prompt_progress"]
    if (sum(p[2] for p in progress) != row["prefill_rows"]
            or any(off < 0 or n <= 0 or off + n > total for _, off, n, total in progress)):
        raise ValueError(f"invalid prompt offsets at {seq}")
    cap = row["budget"]
    actual = False
    if cap is not None:
        if (cap not in CHUNKS[row["shape"]] or row["prefill_rows"] > cap
                or row["decode_max"] != bin_end(row["active_decoders"])
                or row["decision"] not in ("probe_chunk", "deadline")):
            raise ValueError(f"invalid budget at {seq}")
        actual = any(rid == row["target"] and n == cap and cap < row["offered"]
                     and off + n < total and shape(total, off) == row["shape"]
                     for rid, off, n, total in progress)
    if actual != row["hit"]:
        raise ValueError(f"false or missing hit at {seq}")


def records(directory, window=None):
    """Read one drained six-rank engine run. Match all steps before filtering."""
    seen = set()
    common = None
    for file in sorted(Path(directory).glob("prefill-*.jsonl")):
        with file.open(encoding="utf8") as src:
            hdr = json.loads(next(src, ""))
            rank, pid = hdr["rank"], hdr["pid"]
            if (rank not in range(6) or rank in seen or file.name != f"prefill-{pid}.jsonl"
                    or hdr["kind"] != "config" or hdr["schema"] != SCHEMA
                    or hdr["scheduler"] != SCHEDULER or hdr["fallback"] is not None
                    or hdr["profile"]["layout"] != "ep6" or not hdr["visible"]
                    or hdr["enabled"] != (hdr["mode"] in ("probe", "active"))):
                raise ValueError(f"invalid or disabled B1-P config in {file.name}")
            seen.add(rank)
            identity = hdr["profile"], hdr["mode"], hdr["costs_sha256"]
            if common is not None and common != identity:
                raise ValueError("inconsistent rank configurations")
            common = identity
            cfg = json.loads((file.parent / f"scheduler-{pid}.jsonl").read_bytes())
            if (cfg["class"] != SCHEDULER or not cfg["async_scheduling"]
                    or cfg["max_num_batched_tokens"] != 1024):
                raise ValueError("unexpected scheduler in native evidence")
            with (file.parent / f"steps-{pid}.jsonl").open(encoding="utf8") as steps:
                found = False
                for seq, pair in enumerate(zip_longest(src, steps), 1):
                    if None in pair:
                        raise ValueError(f"missing step on rank {rank} at {seq}")
                    row, native = map(json.loads, pair)
                    _check_step(row, native, seq)
                    if window and not window[0] <= row["start_us"] <= row["end_us"] <= window[1]:
                        continue
                    found = True
                    yield hdr, row
                if not found:
                    raise ValueError(f"no complete steps for rank {rank}")
    if seen != set(range(6)):
        raise ValueError(f"expected exactly six ranks, found {sorted(seen)}")


def summarize(directory, window=None):
    decisions, budgets, hits, steps = Counter(), Counter(), Counter(), Counter()
    scheduler_us, mixed_us, mixed_gaps = [], [], []
    second_us, split_us, extension_us = [], [], []
    progress, split = defaultdict(list), {}
    preemptions = resumed = short_hits = 0
    for hdr, row in records(directory, window):
        rank = hdr["rank"]
        steps[rank] += 1
        scheduler_us.append(row["scheduler_us"])
        decisions[row["decision"]] += 1
        preemptions += row["preemptions"]
        if row["budget"] is not None:
            budgets[row["budget"]] += 1
        if row["hit"]:
            hits[row["budget"]] += 1
            short_hits += int(row["shape"] == "short")
        if row["prefill_rows"] and row["decode_rows"]:
            mixed_us.append(row["end_us"] - row["start_us"])
            if row["gap_us"] is not None:
                mixed_gaps.append(row["gap_us"])
        for rid, off, n, total in row["prompt_progress"]:
            key = (rank, rid)
            if key in split and split[key][0] == off:
                _, begin, first_end, is_short = split.pop(key)
                if is_short:
                    if off + n != total:
                        raise ValueError("unexpected third slice in a short prompt")
                    second_us.append(row["end_us"] - row["start_us"])
                    split_us.append(row["end_us"] - begin)
                    extension_us.append(row["end_us"] - first_end)
                resumed += 1
            if row["hit"] and row["target"] == rid:
                split[key] = off + n, row["start_us"], row["end_us"], row["shape"] == "short"
            if total > 2048:
                progress[key].append((row["start_us"], off, n, total))
    long = []
    for (rank, rid), chunks in progress.items():
        long.append(dict(rank=rank, request_id=rid, slices=len(chunks), total=chunks[0][3],
                         initial_offset=chunks[0][1], furthest=max(o+n for _, o, n, _ in chunks),
                         max_interval_us=max((b[0]-a[0] for a, b in zip(chunks, chunks[1:])),
                                             default=None)))
    return dict(mode=hdr["mode"], costs_sha256=hdr["costs_sha256"], window_us=window,
                steps_by_rank=dict(steps), decisions=dict(decisions), preemptions=preemptions,
                budgets=dict(budgets), hits=dict(hits), hit_steps=sum(hits.values()),
                hit_fraction=sum(hits.values()) / sum(budgets.values()) if budgets else None,
                short_hits=short_hits, resumed_hits=resumed, unresolved_hits=len(split),
                short_second_step_p95_us=p95(second_us), short_both_steps_p95_us=p95(split_us),
                short_callback_interval_p95_us=p95(extension_us),
                scheduler_p95_us=p95(scheduler_us), mixed_service_p95_us=p95(mixed_us),
                mixed_decode_gap_p95_us=p95(mixed_gaps), long_progress=long)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--window-us", type=int, nargs=2, metavar=("START", "END"))
    parser.add_argument("--require-hit", action="store_true")
    args = parser.parse_args()
    result = summarize(args.directory, args.window_us)
    print(json.dumps(result, indent=2))
    if args.require_hit and (not result["hit_steps"] or result["hit_steps"] != result["resumed_hits"]):
        raise SystemExit("No verified hit, or at least one hit lacks a matching resume")


if __name__ == "__main__":
    main()
