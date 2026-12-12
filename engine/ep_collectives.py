"""Check serialized successors and common collective residency across eight live K0 streams."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median


def read_lane(source, scopes):
    path = Path(source["file"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError(f"trace digest mismatch in {path}")
    with gzip.open(path, "rt", encoding="utf-8") as fp:
        trace = json.load(fp)
    base = trace["baseTimeNanoseconds"]
    kernels = sorted((x for x in trace["traceEvents"] if x.get("cat") == "kernel"
                      and x.get("ph") == "X"), key=lambda x: x["ts"])
    blocks = [[] for _ in scopes]
    previous_end = 0
    for i, event in enumerate(kernels):
        start = base + round(event["ts"] * 1000)
        end = start + round(event["dur"] * 1000)
        if "ncclDevKernel_" in event["name"]:
            idx, = [j for j, scope in enumerate(scopes)
                    if int(scope["start_ns"]) <= start < end <= int(scope["end_ns"])]
            block = blocks[idx]
            op, required = (("AllGather", "moe_align_block_size_kernel") if len(block) % 2 == 0
                            else ("ReduceScatter", "rms_norm"))
            successor = kernels[i+1]
            left, right = event["args"], successor["args"]
            gap = base + round(successor["ts"] * 1000) - end
            if not (op in event["name"] and required in successor["name"]
                    and left["device"] == right["device"] == source["rank"]
                    and left["stream"] == right["stream"] and left["graph id"] == right["graph id"]
                    and previous_end <= start and gap >= 0):
                raise ValueError(f"unexpected overlap or successor at {path} kernel {i}")
            block.append(dict(physical=source["physical"], rank=source["rank"],
                              external_id=int(scopes[idx]["external_id"]), start_ns=start, end_ns=end,
                              kernel=event["name"], successor=successor["name"], gap_ns=gap,
                              stream=left["stream"], graph=left["graph id"]))
        previous_end = max(previous_end, end)
    if len(blocks) != 8 or any(len(batch) != 96 for batch in blocks):
        raise ValueError(f"expected eight passes with 48 gather/scatter pairs in {path}")
    return blocks


def analyze(meta, records, passes, collectives):
    tag = meta["diagnostic"]
    ranks = meta["ranks"]
    if sum(r["active_requests"] for r in ranks) != 8 or not all(r["active_requests"] for r in ranks):
        raise ValueError("expected all ranks to participate in eight-stream decoding")
    scopes = [sorted((row for row in records if row["diagnostic"] == tag and
                      int(row["rank"]) == r["rank"] and row["uuid"] == r["uuid"]),
                     key=lambda row: int(row["start_ns"])) for r in ranks]
    lanes = [read_lane(rank, rows) for rank, rows in zip(ranks, scopes)]
    windows = []
    sample = None
    peak = 0
    for step, blocks in enumerate(zip(*lanes)):
        total = 0
        for ordinal, members in enumerate(zip(*blocks)):
            entry = max(m["start_ns"] for m in members)
            exit_time = min(m["end_ns"] for m in members)
            if entry >= exit_time or (windows and entry < windows[-1]["end_ns"]):
                raise ValueError(f"unaligned rank captures for {tag}, pass {step}, event {ordinal}")
            duration = exit_time - entry
            total += duration
            peak = max(peak, *(m["gap_ns"] for m in members))
            interval = dict(diagnostic=tag, pass_index=step, layer=ordinal//2,
                            operation=("AllGather", "ReduceScatter")[ordinal % 2],
                            start_ns=entry, end_ns=exit_time, all_ranks_ns=duration,
                            arrival_spread_ns=entry-min(m["start_ns"] for m in members),
                            exit_spread_ns=max(m["end_ns"] for m in members)-exit_time)
            windows.append(interval)
            if sample is None or duration > sample["all_ranks_ns"]:
                sample = dict(**interval, per_rank=members)
        first = min(int(rows[step]["start_ns"]) for rows in scopes)
        last = max(int(rows[step]["end_ns"]) for rows in scopes)
        passes.append(dict(diagnostic=tag, pass_index=step, first_scope_ns=first, last_scope_ns=last,
                           span_ms=(last-first)/1e6, all_ranks_ms=total/1e6,
                           all_ranks_fraction=total/(last-first)))
    collectives.extend(windows)
    return dict(diagnostic=tag, service=meta["service"], physical=[r["physical"] for r in ranks],
                requests_by_rank=[r["active_requests"] for r in ranks],
                checked_successors=len(windows)*len(ranks), max_gap_ns=peak, longest=sample,
                medians={k: median(p[k] for p in passes if p["diagnostic"] == tag)
                         for k in ("span_ms", "all_ranks_ms", "all_ranks_fraction")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path, help="K0 directory generated by engine/ep_attention.py")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    info = json.loads((args.audit / "comparison.json").read_bytes())
    with (args.audit / "decode-scopes.csv").open(encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    passes, collectives = [], []
    summary = {k: analyze(info[k], rows, passes, collectives) for k in ("short", "long")}
    summary["scope"] = ("Each interval intersects the same NCCL operation on every GPU on the "
                        "host Kineto timeline. It excludes arrival skew. The same-stream successor "
                        "in each CUDA graph follows the collective without another overlapping kernel. "
                        "Residency includes NCCL synchronization. GPU clock alignment and profiler "
                        "overhead limit precision. These intervals cannot identify the causal GPU.")
    args.out.mkdir(exist_ok=False)
    for name, data in (("passes", passes), ("collectives", collectives)):
        with (args.out / (name + ".csv")).open("x", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()
