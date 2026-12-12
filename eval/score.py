"""Recompute one run. Keep client, engine, and queue clocks distinct."""
import argparse
import hashlib
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "moe-ep-topology-study/high-concurrency"))
from measure_decode_progress import coverage


def rows_from(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load(path):
    return list(rows_from(path))


def index(rows):
    out = {r["request_id"]: r for r in rows}
    if len(out) != len(rows):
        raise ValueError("duplicate request_id")
    return out


def percentile(xs, q=.95):
    return sorted(xs)[math.ceil(len(xs) * q) - 1] if xs else None


def queue_stats(rows, start, stop, rate):
    selected = sorted((r for r in rows if start <= r["at_us"] < stop), key=lambda r: r["at_us"])
    if len(selected) < 2 or stop - start < 120_000_000:
        return {"stable": None, "reason": "insufficient queue observations"}
    times = [start] + [r["at_us"] for r in selected] + [stop]
    if max(b-a for a,b in zip(times,times[1:])) > 2_000_000:
        return {"stable": None, "reason": "queue sampling gap exceeds 2 seconds"}
    tolerance = max(1, rate)
    first = [r["waiting"] for r in selected if r["at_us"] < start + 60_000_000]
    last = [r["waiting"] for r in selected if r["at_us"] >= stop - 60_000_000]
    midpoint = min(selected, key=lambda r: abs(r["at_us"] - (start + stop)//2))
    growth = selected[-1]["outstanding"] - midpoint["outstanding"]
    delta = st.mean(last) - st.mean(first)
    return {"stable": delta <= tolerance and growth <= tolerance, "tolerance": tolerance,
            "mean_waiting_tail_minus_head": delta, "second_half_outstanding_growth": growth}


def score(args):
    meta = json.loads((args.run / "client-meta.json").read_text())
    if meta["manifest_sha256"] != hashlib.sha256(args.manifest.read_bytes()).hexdigest():
        raise ValueError("manifest hash differs from replay")
    plan = index(load(args.manifest))
    client = index(load(args.run / "client.jsonl"))
    if not client.keys() <= plan.keys():
        raise ValueError("unplanned client records")
    tokens = index(load(args.tokens)) if args.tokens else {}
    server_win = args.server_start_us is not None
    if server_win and not args.tokens:
        raise ValueError("server window requires token log")
    start = round(args.start_s * 1e6)
    span = round(args.duration_s * 1e6)
    stop = start + span
    report = []
    for rid, row in plan.items():
        if not start <= row["arrival_offset_us"] < stop:
            continue
        c = client.get(rid, {})
        server = tokens.get(rid)
        event_times = server["token_times_us"] if server else []
        count = len(event_times) if server else c.get("usage", {}).get("completion_tokens")
        send = c.get("send_us")
        chunks = [ck["at_us"] for ck in c.get("chunks", [])]
        ttft = chunks[0] - send if chunks and send is not None else None
        gaps = [b-a for a,b in zip(chunks, chunks[1:])]
        p95 = percentile(gaps)
        prompt_count = c.get("usage", {}).get("prompt_tokens", row["input_tokens"])
        ttft_limit = (2 if prompt_count <= 2048 else 8) * 1_000_000
        single = count == 1 and c.get("finish_reason") == "stop"
        stream_ok = p95 <= 100_000 if p95 is not None else single
        ttft_ok = ttft is not None and ttft <= ttft_limit
        passed = bool(c.get("status") == "success" and ttft_ok and stream_ok)
        target = meta["origin_us"] + row["arrival_offset_us"]
        if c and c["scheduled_us"] != target:
            raise ValueError(f"corrupt schedule {rid}")
        report.append({"request_id": rid, "planned_us": target, "input_tokens": prompt_count,
                       "status": c.get("status", "missing"), "passes": passed, "single": single,
                       "ttft_ok":ttft_ok, "stream_ok":stream_ok,
                       "prompt_count_matches": row["input_tokens"] == prompt_count,
                       "usage_output_count_matches": count == c.get("usage", {}).get("completion_tokens", count),
                       "send_late_us": send-target if send is not None else None,
                       "dispatch_late_us": c["dispatch_us"]-target if c else None,
                       "ttft_us": ttft, "client_chunk_p95_us": p95, "tokens": count,
                       "token_record": server is not None,
                       "server_tpot_us": (event_times[-1]-event_times[0])/(len(event_times)-1) if len(event_times)>1 else None,
                       "server_itl_p95_us": percentile([b-a for a,b in zip(event_times,event_times[1:])])})
    if not report or span <= 0:
        raise ValueError("empty measurement window")
    def metric(key, q=.95):
        return percentile([r[key] for r in report if r[key] is not None], q)
    passed = sum(r["passes"] for r in report)
    lag = metric("send_late_us", .99)
    metric_valid = (lag is not None and lag <= args.lag_limit_ms*1000 and
                    metric("dispatch_late_us", .99) is not None and
                    metric("dispatch_late_us", .99) <= args.lag_limit_ms*1000 and
                    all(r["status"] != "missing" and r["prompt_count_matches"] for r in report))
    result = {"workload": meta["workload"], "window_duration_s": span/1e6, "window_start_s": args.start_s,
              "manifest_sha256":meta["manifest_sha256"], "clock":meta.get("clock"), "planned": len(report),
              "passes": passed, "success": sum(r["status"] == "success" for r in report),
              "single": sum(r["single"] for r in report), "send_late_p99_us":lag,
              "dispatch_late_p99_us":metric("dispatch_late_us", .99), "lag_limit_ms": args.lag_limit_ms,
              "p95_ttft_us":metric("ttft_us"), "p95_of_request_chunk_p95_us": metric("client_chunk_p95_us"),
              "p95_of_request_itl_p95_us": metric("server_itl_p95_us"), "p95_tpot_us":metric("server_tpot_us"),
              "pass_ratio":passed/len(report), "goodput_rps":passed*1e6/span,
              "send_valid":metric_valid, "accepted_levels":[], "queue":{"stable":None}}
    result["observed_samples"]={k:sum(r[k] is not None for r in report) for k in
                                 ("send_late_us","ttft_us","client_chunk_p95_us","server_itl_p95_us","server_tpot_us")}
    for label, predicate in [("short", lambda n:n<=2048), ("long", lambda n:n>2048)]:
        result[f"{label}_p95_ttft_us"] = percentile([r["ttft_us"] for r in report if predicate(r["input_tokens"]) and r["ttft_us"] is not None])
    result["failure_reasons"] = {
        "transport_or_incomplete":sum(r["status"]!="success" for r in report),
        "ttft_only":sum(r["status"]=="success" and not r["ttft_ok"] and r["stream_ok"] for r in report),
        "stream_only":sum(r["status"]=="success" and r["ttft_ok"] and not r["stream_ok"] for r in report),
        "ttft_and_stream":sum(r["status"]=="success" and not r["ttft_ok"] and not r["stream_ok"] for r in report)}
    if server_win:
        s0 = args.server_start_us
        s1 = getattr(args,"server_stop_us",None)
        if s1 is None:
            s1 = s0 + span
        if s1 <= s0:
            raise ValueError("nonpositive engine measurement window")
        if not tokens.keys() <= plan.keys():
            raise ValueError("unknown engine request IDs in run-isolated event file")
        result["progress"] = coverage(tokens.values(), s0, s1, 100_000, [8,16,32,64,128,256])
        result["engine_window_s"] = (s1 - s0)/1e6
        result["output_tokens_s"] = sum(s0<=t<s1 for r in tokens.values() for t in r["token_times_us"]) * 1e6/(s1-s0)
        result["matched_engine"] = all((r["status"] != "success" and r["ttft_us"] is None) or
                                       (r["token_record"] and r["usage_output_count_matches"]) for r in report)
        if args.queue:
            result["queue"] = queue_stats(load(args.queue), s0, s1, len(report)*1e6/span)
        if (meta["workload"] == "formal" and result["matched_engine"] and metric_valid and
                span >= 600_000_000 and result["pass_ratio"] >= .95 and result["queue"]["stable"]):
            result["accepted_levels"] = [int(k) for k,v in result["progress"]["fraction_at_or_above"].items() if v>=.9]
    if args.details:
        args.details.write_text("".join(json.dumps(r)+"\n" for r in report))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--start-s", type=float, default=0)
    p.add_argument("--duration-s", type=float, required=True)
    p.add_argument("--tokens", type=Path)
    p.add_argument("--server-start-us", type=int)
    p.add_argument("--server-stop-us", type=int, help="independently aligned server end timestamp")
    p.add_argument("--queue", type=Path)
    p.add_argument("--lag-limit-ms", type=float, required=True)
    p.add_argument("--details", type=Path)
    print(json.dumps(score(p.parse_args()), indent=2))
