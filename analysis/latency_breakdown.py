"""Attribute matched-request delays using only intervals measured on the same clock."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path


def read_ids(path):
    result = {}
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            rid = r["request_id"]
            if rid in result:
                raise ValueError(f"duplicate request {rid}; use a run-isolated log")
            result[rid] = r
    return result


def p95(values):
    return sorted(values)[math.ceil(.95*len(values))-1] if values else None


def gaps(times):
    return [b-a for a,b in zip(times,times[1:])]


def main(a):
    client = read_ids(a.client)
    routes = read_ids(a.assembled/"routes.jsonl")
    tokens = read_ids(a.assembled/"tokens.jsonl")
    counts = Counter()
    with a.out.open("x") as out:
        for rid, c in client.items():
            if c["status"]!="success" or rid not in routes or rid not in tokens:
                counts["failure_or_unmatched"] += 1
                continue
            times = tokens[rid]["token_times_us"]
            visible = [k["at_us"] for k in c["chunks"]]
            if not times or not visible:
                counts["empty"] += 1
                continue
            local = visible[0] - c["send_us"]
            server = times[0] - routes[rid]["server_us"]
            if server < 0:
                raise ValueError("server clocks or run IDs disagree")
            sg, cg = p95(gaps(times)), p95(gaps(visible))
            row = dict(request_id=rid, replica=routes[rid]["replica"], client_ttft_us=local,
                       route_to_first_commit_us=server, outside_engine_residual_us=local-server,
                       server_itl_p95_us=sg, client_gap_p95_us=cg,
                       visible_chunks=len(visible), committed_tokens=len(times))
            if sg is not None and cg is not None:
                counts[f"server_{'over' if sg>100000 else 'within'}_client_{'over' if cg>100000 else 'within'}_100ms"] += 1
            print(json.dumps(row),file=out)
    print(json.dumps(counts))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("client",type=Path)
    p.add_argument("assembled",type=Path,help="output directory from eval/assemble.py")
    p.add_argument("out",type=Path)
    main(p.parse_args())
