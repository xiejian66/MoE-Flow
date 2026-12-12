"""Build a scheduled-arrival replay from an official Azure conversation trace window.

Public source: Azure/AzurePublicDataset, conversation trace accompanying
Patel et al., Splitwise (ISCA 2024). Fields are lengths and invocation times.
This manifest contains no prompt text and is independent of measured GPU results.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path

SOURCE = "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv"
SOURCE_SHA256 = "2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8"
WINDOWS = {"calibration": 0, "holdout": 600, "busy": 1800}
WINDOW_SECONDS = 300


def load_trace(raw):
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"Unexpected Azure trace SHA-256: {digest}")
    rows = []
    for source_row, row in enumerate(csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))):
        # Azure uses seven fractional digits. Python 3.10 accepts six for microseconds.
        seconds, fraction = row["TIMESTAMP"].split(".")
        timestamp = datetime.fromisoformat(f"{seconds}.{fraction[:6]}")
        rows.append((timestamp, source_row,
                     int(row["ContextTokens"]), int(row["GeneratedTokens"])))
    rows.sort()
    origin = rows[0][0]
    return [((timestamp-origin).total_seconds(), idx, inputs, outputs)
            for timestamp, idx, inputs, outputs in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Use a local copy of the pinned official CSV")
    parser.add_argument("--window", choices=WINDOWS, default="holdout")
    parser.add_argument("--rate", type=float, help="Mean offered RPS after scaling arrival intervals")
    parser.add_argument("--periods", type=int, default=1, help="Repeat only when the requested run needs a longer schedule")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.periods < 1 or (args.rate is not None and (not math.isfinite(args.rate) or args.rate <= 0)):
        parser.error("periods and mean offered RPS must be positive and finite")
    if args.csv:
        raw = args.csv.read_bytes()
    else:
        with urllib.request.urlopen(SOURCE, timeout=30) as response:
            raw = response.read()
    rows = load_trace(raw)
    start = WINDOWS[args.window]
    selection = [row for row in rows if start <= row[0] < start + WINDOW_SECONDS]
    original_rate = len(selection) / WINDOW_SECONDS
    factor = args.rate / original_rate if args.rate is not None else 1.0
    counts = Counter(int(t-start) for t, *_ in selection)
    h = hashlib.sha256()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as f:
        for period in range(args.periods):
            for t, idx, inputs, outputs in selection:
                event = {"request_id": f"{args.window}-{period}-{idx}", "source_row":idx,
                         "arrival_offset_us": round((period*WINDOW_SECONDS+t-start)*1_000_000/factor),
                         "input_tokens_target":inputs, "output_tokens_target":outputs}
                line = (json.dumps(event,separators=(",",":"))+"\n").encode()
                f.write(line)
                h.update(line)
    meta = {"attribution":"Patel et al., Splitwise, ISCA 2024; Microsoft Azure public conversation trace",
            "source":SOURCE, "source_sha256":SOURCE_SHA256,
            "source_rows_total":len(rows), "source_span_s":round(rows[-1][0],6),
            "source_median_input_tokens":statistics.median(r[2] for r in rows),
            "source_median_output_tokens":statistics.median(r[3] for r in rows),
            "source_offset_s":start, "source_window_s":WINDOW_SECONDS,
            "source_window_rows":len(selection), "source_window_mean_rps":original_rate,
            "source_window_peak_requests_in_1s_bin":max(counts.values()),
            "time_scale":factor, "periods":args.periods,
            "offered_rate_rps":original_rate*factor,
            "scheduled_window_s":WINDOW_SECONDS*args.periods/factor,
            "scheduled_requests":len(selection)*args.periods, "manifest_sha256":h.hexdigest()}
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2)+"\n",encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
