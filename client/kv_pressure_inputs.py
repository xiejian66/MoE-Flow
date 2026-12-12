"""Make simultaneous 4096→512 requests on 32 distinct development documents routed to the PP replica."""
import argparse
import hashlib
import json
from pathlib import Path
from aux_qa import Replica, static_replica


def build(source, output):
    replicas = [Replica("main", 18101, 3), Replica("aux", 18102, 1)]
    seen = set()
    selected = []
    for line in source.read_text().splitlines():
        r = json.loads(line)
        if not r["request_id"].startswith("development-qa-"):
            raise ValueError("expected a development-only QA plan")
        if r["input_tokens"] != 4096 or r["doc_id"] in seen:
            continue
        nonce = 0
        while True:
            rid = f"kv-pressure-aux-{len(selected)}-{nonce}"
            if static_replica(replicas, rid).name == "aux":
                break
            nonce += 1
        selected.append(dict(r, request_id=rid, source_request_id=r["request_id"], arrival_offset_us=0,
                             ignore_eos=True, max_tokens=512, output_tokens_target=512))
        seen.add(r["doc_id"])
        if len(selected) == 32:
            break
    if len(selected) != 32:
        raise ValueError("need 32 distinct documents at exactly 4096 rendered tokens")
    with output.open("x") as f:
        for row in selected:
            print(json.dumps(row,ensure_ascii=False,separators=(",",":")),file=f)
    return dict(requests=len(selected),distinct_documents=len(seen),total_prefill_tokens=32*4096,
                total_requested_output_tokens=32*512,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                sha256=hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    print(json.dumps(build(args.source,args.output),indent=2))
