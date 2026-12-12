"""Build conservative per-shape wall-clock step estimates from S2 development logs."""
import argparse
import collections
import json
import math
from pathlib import Path


def bucket(rows):
    return 0 if rows == 0 else 1 << (rows-1).bit_length()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--server-window-us", nargs=2, type=int, action="append", metavar=("START","END"),
                   help="Train only on complete steps of dedicated calibration replays. Repeat for disjoint windows.")
    args = p.parse_args()
    by_shape = collections.defaultdict(list)
    for path in args.logs:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if args.server_window_us and not any(lo <= row["start_us"] <= row["end_us"] <= hi
                                                 for lo, hi in args.server_window_us):
                continue
            key = (bucket(row["active_decoders"]), bucket(row["prefill_rows"]))
            by_shape[key].append((row["end_us"]-row["start_us"], row["prefill_rows"]))
    costs = []
    for (dec, pre), values in sorted(by_shape.items()):
        times = sorted(t for t, _ in values)
        costs.append(dict(decode_max=dec, prefill_max=max(n for _, n in values),
                          samples=len(values), p95_us=times[math.ceil(.95*len(times))-1]))
    if not costs:
        raise ValueError("no training steps in selected interval")
    with args.out.open("x") as out:
        json.dump(costs, out, indent=2)
