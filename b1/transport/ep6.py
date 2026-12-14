"""Align one short single-host EP6 Kineto recording, without modifying the worker."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def summarize(values):
    values = sorted(values)
    if not values:
        return None
    return {"n": len(values), "p50_us": round(median(values) / 1000, 3),
            "p95_us": round(values[math.ceil(len(values) * .95) - 1] / 1000, 3)}


def lane(path, rank):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        trace = json.load(f)
    base = int(trace["baseTimeNanoseconds"])
    rows = []
    marlin = []
    for event in trace["traceEvents"]:
        if event.get("ph") != "X" or event.get("cat") != "kernel":
            continue
        name = event["name"]
        start = base + round(event["ts"] * 1000)
        stop = start + round(event["dur"] * 1000)
        if name.startswith("ncclDevKernel_") and ("AllGather" in name or "ReduceScatter" in name):
            if int(event["args"]["device"]) != rank or stop <= start:
                raise ValueError(f"invalid device or time in {path}")
            op = "AG" if "AllGather" in name else "RS"
            rows.append((start, stop, op))
        elif "marlin_moe" in name.lower():
            marlin.append((start, stop))
    rows.sort()
    marlin.sort()
    result, i = [], 0
    for index, (start, end, op) in enumerate(rows):
        if op != ("AG", "RS")[index % 2]:
            raise ValueError(f"unexpected collective order, rank {rank} position {index}")
        between = None
        kernels = []
        if op == "RS":
            prev = rows[index-1][1]
            between = start - prev
            while i < len(marlin) and marlin[i][0] < start:
                a, b = marlin[i]
                if a >= prev and b <= start:
                    kernels.append((a, b))
                i += 1
        # Union of local Marlin intervals. Do not double count overlapping streams.
        union, tail = 0, 0
        for a, b in kernels:
            union += max(0, b - max(a, tail))
            tail = max(b, tail)
        result.append((start, end, op, between, union if kernels else None))
    return result


def align(lanes, passes):
    if len(lanes) != 6 or passes < 1 or min(map(len, lanes)) < passes * 96:
        raise ValueError("insufficient complete 48-layer EP6 passes")
    for i, members in enumerate(zip(*lanes)):
        if i >= passes * 96:
            return
        entry = max(x[0] for x in members)
        exit_ns = min(x[1] for x in members)
        if entry >= exit_ns:
            raise ValueError(f"no common GPU interval at position {i}, reject alignment")
        late = [r for r, row in enumerate(members) if row[0] == entry]
        spread = entry - min(x[0] for x in members)
        for rank, (start, end, op, between, marlin) in enumerate(members):
            if op != ("AG", "RS")[i % 2]:
                raise ValueError("collective mismatch")
            yield dict(step=i//96, layer=(i%96)//2, op=op, rank=rank,
                       start_ns=start, end_ns=end, skew_ns=spread,
                       before_last_ns=entry-start, common_ns=exit_ns-entry,
                       last=(len(late) == 1 and rank == late[0]),
                       local_ag_to_rs_ns=between, local_marlin_ns=marlin)


def run(service, prefix, passes, out):
    env = dict(line.split("=", 1) for line in (service / "launch.env").read_text().splitlines()
               if "=" in line)
    cards = [int(x) for x in env["physical_cards"].split(",")]
    uuids = env["CUDA_VISIBLE_DEVICES"].split(",")
    if (env["layout"] != "ep6" or len(cards) != len(uuids) or len(cards) != 6
            or len(set(cards)) != 6 or len(set(uuids)) != 6):
        raise ValueError("expected exactly six distinct EP6 cards")
    paths = []
    for rank in range(6):
        path, = (service / "trace").glob(f"{prefix}_dp{rank}_pp0_*.pt.trace.json.gz")
        paths.append(path)
    lanes = [lane(p, i) for i, p in enumerate(paths)]
    rows = list(align(lanes, passes))
    for row in rows:
        row.update(physical=cards[row["rank"]], uuid=uuids[row["rank"]])
    result = dict(prefix=prefix, aligned_passes=passes, available=[len(x) for x in lanes],
                  sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    for phase, select in (("first", lambda n: n == 0), ("later", lambda n: n > 0)):
        result[phase] = {}
        for op in ("AG", "RS"):
            segment = [r for r in rows if select(r["step"]) and r["op"] == op]
            if not segment:
                continue
            once = [r for r in segment if r["rank"] == 0]
            late = Counter(r["physical"] for r in segment if r["last"])
            per_card = {}
            for card in cards:
                card_rows = [x for x in segment if x["physical"] == card]
                per_card[card] = dict(
                    last_entries=late[card],
                    marlin=summarize(x["local_marlin_ns"] for x in card_rows
                                     if x["local_marlin_ns"] is not None),
                    ag_end_to_rs_start=summarize(x["local_ag_to_rs_ns"] for x in card_rows
                                                 if x["local_ag_to_rs_ns"] is not None))
            result[phase][op] = dict(skew=summarize(x["skew_ns"] for x in once),
                                     common=summarize(x["common_ns"] for x in once),
                                     physical=per_card)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "layers.csv").open("x", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", type=Path, help="directory with launch.env and trace/")
    parser.add_argument("prefix", help="profile prefix before _dp0_pp0_")
    parser.add_argument("out", type=Path, help="new output directory")
    parser.add_argument("--passes", type=int, default=4)
    args = parser.parse_args()
    result = run(args.service, args.prefix, args.passes, args.out)
    print(json.dumps(result.get("later")))
