"""Convert gateway events to one server-clock series for eval/score.py."""
import argparse
import json
from pathlib import Path


def samples(lines):
    outstanding = 0
    for line in lines:
        row = json.loads(line)
        kind = row["event"]
        if kind == "route":
            outstanding += 1
        elif kind == "end":
            outstanding -= 1
            if outstanding < 0:
                raise ValueError("gateway log starts after admission or duplicates an end")
        elif kind == "sample":
            observed = row["replicas"]
            valid = all("num_requests_waiting" in r["metrics"] and
                        0 <= row["server_us"]-r["sample_us"] <= 2_000_000 for r in observed)
            if valid:
                yield dict(at_us=row["server_us"], outstanding=outstanding,
                           waiting=sum(r["metrics"]["num_requests_waiting"] for r in observed),
                           replicas=observed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("routes", type=Path, help="complete gateway log from process start")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with args.routes.open(encoding="utf8") as routes, args.out.open("w", encoding="utf8") as out:
        for row in samples(routes):
            print(json.dumps(row), file=out)
