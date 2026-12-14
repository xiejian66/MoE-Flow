"""Read PP diagnostics after draining traffic. All reported timings are in us."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median

from .protocol import MAX_ROWS, ROW_BYTES, WIDTH


def stats(values):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return {"n": 0}
    return dict(n=len(vals), median=round(median(vals), 3),
                p95=round(vals[math.ceil(.95 * len(vals)) - 1], 3))


def timing_by_rows(calls, stream_times):
    """Group by originating forward shape, including feedback consumed later."""
    rows = defaultdict(lambda: defaultdict(list))
    for send, recv in zip(*calls):
        times = rows[str(send["physical"])]
        # Same-host processes share the monotonic clock. Rank 1 may block
        # before rank 0 even enters send. Neither interval is NCCL-only time.
        skew = (recv["begin_ns"] - send["begin_ns"]) / 1000
        times["recv_minus_send_enter_us"].append(skew)
        times["both_entered_to_recv_return_us"].append(recv["host_us"] + min(skew, 0))
        times["sender_metadata_us"].append(send["metadata_host_us"])
        for kind, values in stream_times.items():
            times[kind].append(values.get(send["step"]))
    return {size: {k: stats(v) for k, v in times.items()} for size, times in rows.items()}


def analyze(directory, skip, by_rows=False):
    if skip < 0:
        raise ValueError("skip must be nonnegative")
    result = {}
    calls = []
    stream_times = {}
    for rank in range(2):
        state = json.loads((directory / f"pp-{rank}.json").read_bytes())
        if not (state["rank"] == rank and state["active"] and state["trace"]):
            raise ValueError(f"missing active diagnostic rank {rank}")
        if result.setdefault("mode", state["mode"]) != state["mode"]:
            raise ValueError("mixed PP modes")
        source = directory / f'pp-{rank}-{state["pid"]}.jsonl'
        records = [json.loads(s) for s in source.read_bytes().splitlines()]
        records = [r for r in records if r["step"] is not None and r["step"] > skip]
        steps = [r for r in records if r["kind"] == "forward_call"]
        if not steps or [r["step"] for r in steps] != list(range(skip+1, skip+len(steps)+1)):
            raise ValueError("missing or duplicated PP steps")
        calls.append(steps)
        data = {k: stats(r[k] for r in steps) for k in ("host_us", "metadata_host_us")}
        for kind in (("send_drain", "feedback_consume") if rank == 0 else ("recv_consume",)):
            hosts = [r for r in records if r["kind"] == kind+"_host"]
            valid = {r["step"] for r in hosts if r.get("consumed") is not False}
            events = [r for r in records if r["kind"] == kind and r["step"] in valid]
            times = {r["step"]: r["stream_ms"]*1000 for r in events}
            if len(times) != len(events) or len({r["step"] for r in hosts}) != len(hosts):
                raise ValueError(f"duplicate {kind} timing")
            stream_times[kind] = times
            data[kind] = dict(stats(times.values()), consumed_calls=len(valid),
                              missing_events=len(valid) - len(events))
        result[f"rank_{rank}"] = data
    if len(calls[0]) != len(calls[1]):
        raise ValueError("incomplete PP pair, drain traffic and rerun")
    legacy_flat = 0
    for a, b in zip(*calls):
        if any(a[k] != b[k] for k in ("rows", "sent", "wire_bytes", "header",
                                      "metadata_messages")):
            raise ValueError(f'PP mismatch on step {a["step"]}')
        if a["physical"] != b["physical"]:
            # The frozen trace observed native TP1's 1-D view before its
            # postprocess callback. Accept only the exact BF16 pair contract.
            rows = a["physical"]
            if not (result["mode"] == "trace" and not a["header"]
                    and a["metadata_messages"] == 2 and a["rows"] == a["sent"] == 0
                    and isinstance(rows, int) and 0 < rows <= MAX_ROWS
                    and a["wire_bytes"] == rows * ROW_BYTES
                    and b["physical"] == rows * WIDTH):
                raise ValueError(f'PP mismatch on step {a["step"]}')
            legacy_flat += 1
    if by_rows:
        result["by_physical_rows"] = timing_by_rows(calls, stream_times)
    result.update(steps=len(calls[0]),
                  legacy_flat_receives=legacy_flat,
                  payload_bytes=sum(x["wire_bytes"] for x in calls[0]),
                  metadata_bytes=sum(x["metadata_bytes"] for x in calls[0]),
                  metadata_messages=sum(x["metadata_messages"] for x in calls[0]),
                  trimmed_steps=sum(x["rows"] > x["sent"] for x in calls[0]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--skip", type=int, default=3)
    parser.add_argument("--by-rows", action="store_true",
                        help="separate pair arrival skew and stream waits by sender shape")
    args = parser.parse_args()
    print(json.dumps(analyze(args.directory, args.skip, args.by_rows), indent=2))
