"""Align one 128-token request per A5 replica for simultaneous four-step profiling."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gateway"))
from serve import Replica, static_replica


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    replicas = [Replica("main", 18101, 3), Replica("aux", 18102, 1)]
    selected = {}
    for line in args.source.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["input_tokens"] != 128:
            continue
        owner = static_replica(replicas, row["request_id"]).name
        if owner in selected:
            continue
        # Keep the normal deterministic gateway routing, while making the trace
        # requests unambiguous in the long-lived six-card replica's token log.
        nonce = 0
        while True:
            rid = f"{args.out.stem}-{owner}-{nonce}"
            if static_replica(replicas, rid).name == owner:
                break
            nonce += 1
        selected[owner] = dict(row, request_id=rid, source_request_id=row["request_id"],
                               expected_replica=owner, arrival_offset_us=0, max_tokens=16)
        if len(selected) == 2:
            break
    if len(selected) != 2:
        raise ValueError("Expected a 128-token development request for each replica")
    with args.out.open("x", encoding="utf-8") as dest:
        for row in selected.values():
            print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=dest)
    print(json.dumps({"source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
                      "output_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
                      "request_ids": {k:v["request_id"] for k,v in selected.items()}}))


if __name__ == "__main__":
    main()
