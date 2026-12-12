"""Compare S1 admission decisions with real per-request outcomes on one isolated run."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def by_id(path):
    rows = {}
    with path.open(encoding="utf8") as src:
        for line in src:
            row = json.loads(line)
            rid = row["request_id"]
            if rid in rows:
                raise ValueError(f"duplicate request_id in {path}")
            rows[rid] = row
    return rows


def p95(values):
    values = sorted(v for v in values if v is not None)
    return values[math.ceil(.95 * len(values)) - 1] if values else None


def audit(directory):
    routes = by_id(directory / "routes.jsonl")
    native = by_id(directory / "tokens.jsonl")
    clients = by_id(directory / "per-request.jsonl")
    detail, groups = [], defaultdict(list)
    for rid, client in clients.items():
        route = routes.get(rid)
        replica = route["replica"] if route else "unrouted"
        bucket = "short" if client["input_tokens"] <= 2048 else "long"
        snapshot = next((r for r in route["snapshot"] if r["name"] == replica), {}) if route else {}
        prediction = route.get("estimates", {}).get(replica) if route else None
        commits = native.get(rid, {}).get("token_times_us", [])
        elapsed = (commits[0] - route["server_us"]) / 1000 if commits and route else None
        error = prediction[2] - elapsed if prediction and elapsed is not None else None
        row = dict(request_id=rid, replica=replica, input_bucket=bucket, input_tokens=client["input_tokens"],
                   pending_prompt=snapshot.get("pending_prompt"), active=snapshot.get("active"),
                   oldest_pending_ms=snapshot.get("oldest_pending_ms"), fallback=route.get("fallback") if route else None,
                   predicted_first_ms=prediction[2] if prediction else None, route_to_first_commit_ms=elapsed,
                   prediction_minus_actual_ms=error, client_ttft_ms=client["ttft_us"]/1000 if client["ttft_us"] is not None else None,
                   passes=client["passes"], completed=client["status"] == "success")
        detail.append(row)
        groups[(replica, bucket)].append(row)
    summary = []
    for (replica, bucket), rows in sorted(groups.items()):
        errors = [r["prediction_minus_actual_ms"] for r in rows if r["prediction_minus_actual_ms"] is not None]
        summary.append(dict(replica=replica, input_bucket=bucket, requests=len(rows),
                            completed=sum(r["completed"] for r in rows), passes=sum(r["passes"] for r in rows),
                            fallback_decisions=sum(bool(r["fallback"]) for r in rows), measured_predictions=len(errors),
                            prediction_mae_ms=statistics.mean(map(abs, errors)) if errors else None,
                            prediction_bias_ms=statistics.mean(errors) if errors else None,
                            user_ttft_p95_ms=p95(r["client_ttft_ms"] for r in rows),
                            engine_first_p95_ms=p95(r["route_to_first_commit_ms"] for r in rows)))
    for name, rows in [("route-outcomes.csv", detail), ("route-summary.csv", summary)]:
        with (directory / name).open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assembled", type=Path)
    audit(p.parse_args().assembled)
