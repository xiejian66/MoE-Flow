"""Rescore the same archived WSL arrivals at several latency targets without changing the official scores."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT/"report"
GAPS = (75, 100, 125, 150, 200, 250, 300)
FIRST = ((2, 8), (3, 12), (4, 16))


def successful_streams(rows):
    # An unobservable multi-token gap, an empty answer or an incomplete stream never passes.
    for row in rows:
        if row["status"] != "success" or row["ttft_us"] is None:
            continue
        gap = row["client_chunk_p95_us"]
        if gap is None:
            if not row["single"]:
                continue
            gap = 0
        yield [int(row["input_tokens"] > 2048), row["ttft_us"], gap]


def collect():
    with (REPORT/"overall.csv").open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    for rec in records:
        if rec["workload"] == "smoke":
            continue
        source = ROOT/rec["source"]
        score = json.loads(source.read_bytes())
        details = next(source.parent/name for name in ("request-scores.jsonl", "per-request.jsonl")
                       if (source.parent/name).is_file())
        rows = [json.loads(line) for line in details.read_bytes().splitlines() if line.strip()]
        if (len(rows) != score["planned"] or len({r["request_id"] for r in rows}) != len(rows)
                or sum(r["status"] == "success" for r in rows) != score["success"]):
            raise ValueError(f"arrival denominator mismatch in {details}")
        keys = ("run_id", "phase", "round", "workload", "window_duration_s", "planned", "success",
                "passes", "send_valid", "matched_engine", "short_p95_ttft_us", "long_p95_ttft_us",
                "p95_of_request_chunk_p95_us", "p95_of_request_itl_p95_us", "output_tokens_s", "source")
        meta = {key: rec[key] for key in keys}
        manifest = score.get("manifest_sha256")
        if not manifest:
            manifest = json.loads((source.parent/"client-meta.json").read_bytes())["manifest_sha256"]
        meta.update(selected=rec.get("selected", ""), manifest=manifest,
                    start_s=score.get("window_start_s", 0), details=details.relative_to(ROOT).as_posix())
        streams = list(successful_streams(rows))
        for short, long in FIRST:
            limits = (short*1_000_000, long*1_000_000)
            gaps = sorted(gap for bucket, ttft, gap in streams if ttft <= limits[bucket])
            result = dict(meta, short_limit_s=short, long_limit_s=long, eligible_streams=len(gaps))
            for limit in GAPS:
                result[f"passes_{limit}ms"] = sum(gap <= limit*1000 for gap in gaps)
            if short == 2 and result["passes_100ms"] != int(meta["passes"]):
                raise ValueError(f"failed to reproduce registered score in {details}")
            for target in (90, 95, 99):
                rank = (target*len(rows)+99)//100
                result[f"min_gap_for_{target}pct_ms"] = gaps[rank-1]/1000 if rank <= len(gaps) else None
            yield result, streams


def main():
    table = []
    interactive = []
    for row, streams in collect():
        table.append(row)
        if row["short_limit_s"] == 2:
            interactive.append(dict(row, streams=streams))
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    data = json.dumps(interactive, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    with (REPORT/"slo-sensitivity.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    (REPORT/"slo-sensitivity.html").write_text(html.replace("__RUN_DATA__", data), encoding="utf8")
    print(f"Validated {len(interactive)} original scores and {len(table)} TTFT scenarios")


if __name__ == "__main__":
    main()
