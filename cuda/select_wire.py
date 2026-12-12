"""Rank recorded PP costs and freeze exact-shape choices from real calibration replays."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

FIXED = ("native", "C0", "C1", "C2", "C3")
HISTORICAL = dict(native_bf16="native", raw_pack="C0", fused_prefill_only="C1",
                  split_all="C2", fused_all="C3")


def shape_key(runs):
    # The key preserves physical row order, including padding kept raw by C1.
    return ",".join(f"{count}{'p' if flag else 'r'}" for count, flag in runs)


def inputs(paths):
    for path in paths:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if path.suffix == ".json":
            rec = json.loads(raw)
            yield dict(source=path.as_posix(), sha256=digest, sample=rec["sample"], sample_sha256=rec.get("sample_sha256"),
                       timing_scope=rec.get("source", "preallocated device payload, encode/send/wait/decode"),
                       backend=rec.get("backend","segments"),
                       shape=shape_key(rec["runs"]), rows=rec["rows"], windows=rec["windows_ms"])
        else:
            for line in raw.decode().splitlines():
                if not line.startswith("CUDA_BOUNDARY "):
                    continue
                rec = json.loads(line.partition(" ")[2])
                decode = rec["decode_rows"]
                prefill = rec["rows"] - decode
                runs = [(n, flag) for n, flag in ((decode, False), (prefill, True)) if n]
                yield dict(source=path.as_posix(), sha256=digest, sample="synthetic-historical",
                           shape=shape_key(runs), rows=rec["rows"],
                           windows={HISTORICAL[k]: v for k, v in rec["windows_ms"].items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path, help="bench/repeat logs or replay.json")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--eligibility", type=Path,
                        help="JSON with quality_runs {mode: run ID}, fixed_parent and parent_run")
    parser.add_argument("--freeze", type=Path, help="write a C4 policy once, from real calibration samples")
    args = parser.parse_args()
    records = list(inputs(args.inputs))
    if not records:
        parser.error("no boundary timings in inputs")
    if bool(args.freeze) != bool(args.eligibility):
        parser.error("--freeze and --eligibility are used together")
    out = args.csv.open("x", newline="") if args.csv else sys.stdout
    try:
        writer = csv.writer(out)
        writer.writerow(("source", "sample", "physical_rows", "shape", "rank", "mode", "windows",
                         "median_ms", "min_ms", "max_ms", "delta_from_best_us"))
        for rec in records:
            medians = {m: statistics.median(v) for m, v in rec["windows"].items()}
            best = min(medians.values())
            for i, (mode, mid) in enumerate(sorted(medians.items(), key=lambda kv: kv[1]), 1):
                values = rec["windows"][mode]
                writer.writerow((rec["source"], rec["sample"], rec["rows"], rec["shape"], i, mode, len(values),
                                 f"{mid:.6f}", f"{min(values):.6f}", f"{max(values):.6f}", f"{1000*(mid-best):.3f}"))
    finally:
        if args.csv:
            out.close()
    if not args.freeze:
        return
    eligibility = json.loads(args.eligibility.read_bytes())
    approved = eligibility["quality_runs"]
    fixed = eligibility["fixed_parent"]
    if (not eligibility["parent_run"] or not approved or not approved.keys() <= set(FIXED)
            or not all(approved.values()) or fixed not in approved):
        parser.error("include the measured fixed parent and quality evidence for each allowed mode")
    scores = defaultdict(lambda: defaultdict(list))
    scopes = {r.get("timing_scope") for r in records}
    if len(scopes) != 1:
        parser.error("use one timing scope per policy; the native dictionary path includes metadata and allocation")
    backends = {r.get("backend") for r in records}
    if len(backends) != 1:
        parser.error("use one measured codec backend per policy")
    for rec in records:
        if rec["sample"].startswith("synthetic") or not rec.get("sample_sha256"):
            parser.error("policy calibration takes only real .pt input replays")
        for mode in approved:
            scores[rec["shape"]][mode].append(statistics.median(rec["windows"][mode]))
    choices = {shape: min(costs, key=lambda m: (statistics.median(costs[m]), m != fixed))
               for shape, costs in scores.items()}
    config = dict(version=1, default=fixed, choices=choices, quality_runs=approved,
                  parent_run=eligibility["parent_run"],
                  timing_scope=scopes.pop(), backend=backends.pop(),
                  sources=[{k: rec[k] for k in ("source", "sha256", "sample", "sample_sha256")} for rec in records])
    with args.freeze.open("x", newline="\n", encoding="utf8") as f:
        json.dump(config, f, indent=2)


if __name__ == "__main__":
    main()
