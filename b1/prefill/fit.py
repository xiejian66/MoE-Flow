"""Fit mixed EP6 costs only from a B1-P development probe, using server time."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from .audit import p95, records
from .policy import MAX_AGE_S, MIN_CHECK, MIN_TRAIN, SCHEMA


def _timed(r):
    return (not r["preemptions"] and len(r["prompt_progress"]) == 1
            and r["gap_us"] and r["gap_us"] > 0
            and r["timed_decoders"] == r["decode_rows"] > 0)


def _stats(rows):
    return dict(n=len(rows), peak_us=p95([r[1] for r in rows]),
                service_us=p95([r[2] for r in rows]))


def fit(directory, window=None):
    samples = defaultdict(list)
    pending, devices, rejected = {}, {}, Counter()
    start = created = float("inf")
    end = 0
    for hdr, row in records(directory, window):
        if hdr["mode"] != "probe":
            raise ValueError("costs require an explicit EP6 probe")
        rank = hdr["rank"]
        devices[str(rank)] = hdr["visible"]
        created = min(created, hdr["created_s"])
        start = min(start, row["start_us"])
        end = max(end, row["end_us"])
        first = pending.pop(rank, None)
        if first:
            # Include the subsequent step in both the worst decode gap and
            # the time to the first output. Never sum overlapping step times.
            rid, _, cap, n = first["prompt_progress"][0]
            if (not _timed(row) or row["step"] != first["step"] + 1
                    or tuple(row["prompt_progress"][0]) != (rid, cap, n-cap, n)):
                rejected["invalid_tail"] += 1
            else:
                samples["short", first["decode_max"], cap].append(
                    (first["start_us"], max(first["gap_us"], row["gap_us"]),
                     row["end_us"] - first["start_us"]))
        if row["decision"] not in ("probe_full", "probe_chunk"):
            continue
        if (not _timed(row) or row["decode_rows"] != row["active_decoders"]
                or row["prompt_progress"][0][0] != row["target"]):
            rejected["incomplete_observation"] += 1
            continue
        _, offset, tokens, total = row["prompt_progress"][0]
        cap = row["budget"] or 0
        if cap and not row["hit"]:
            rejected["unbound"] += 1
            continue
        if row["shape"] == "short":
            if cap:
                pending[rank] = row
                continue
            if offset or tokens != total:
                rejected["incomplete_native"] += 1
                continue
        elif not cap and tokens < 768:
            rejected["small_native"] += 1
            continue
        samples[row["shape"], row["decode_max"], cap].append(
            (row["start_us"], row["gap_us"], row["end_us"] - row["start_us"]))
    rejected["trailing_slice"] += len(pending)
    if not 0 <= int(time.time()) - created <= MAX_AGE_S:
        raise ValueError("expired development observations")
    cut = start + (end - start) * 2 // 3
    cells, sparse = [], []
    for (kind, dec, cap), rows in sorted(samples.items()):
        # Keep observations entirely inside their time block.
        train = _stats([r for r in rows if r[0] + r[2] <= cut])
        check = _stats([r for r in rows if r[0] >= cut])
        item = dict(kind=kind, decode_max=dec, cap=cap, train=train, check=check)
        if train["n"] >= MIN_TRAIN and check["n"] >= MIN_CHECK:
            cells.append(item)
        else:
            sparse.append(item)
    return dict(schema=SCHEMA, profile=hdr["profile"], devices=devices, created_s=created,
                window_us=[start, end], split_us=cut, cells=cells, sparse=sparse,
                rejected=dict(rejected), sources={
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for pattern in ("prefill-*", "steps-*", "scheduler-*")
                    for path in sorted(Path(directory).glob(pattern + ".jsonl"))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-us", type=int, nargs=2, metavar=("START", "END"))
    args = parser.parse_args()
    result = fit(args.events, args.window_us)
    with args.output.open("x", encoding="utf8") as dst:
        json.dump(result, dst, indent=2)
        dst.write("\n")
    cells = result["cells"]
    full = {(r["kind"], r["decode_max"]) for r in cells if not r["cap"]}
    if not any(r["cap"] and (r["kind"], r["decode_max"]) in full for r in cells):
        raise SystemExit("Insufficient comparable samples. See sparse cells. Keep native.")
    print(json.dumps(dict(output=str(args.output), cells=len(cells), rejected=result["rejected"])))


if __name__ == "__main__":
    main()
