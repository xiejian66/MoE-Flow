"""Pair EP6 kernels by physical rank and the first four complete 48-layer collective sequences."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

from replica_timeline import intersect, kernel_type, read_kineto, union_ns


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_table(path, rows):
    with path.open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def request_check(replay, manifest, primary):
    meta = json.loads((replay / "client-meta.json").read_text(encoding="utf-8"))
    if meta["manifest_sha256"] != digest(manifest) or meta["model"] != "qwen":
        raise ValueError("replay model or manifest mismatch")
    if [s for s in manifest.read_bytes().splitlines() if json.loads(s)["expected_replica"] == "main"] != [primary]:
        raise ValueError("different primary request or more than one primary request")
    row = json.loads(primary)
    records = [json.loads(s) for s in (replay / "client.jsonl").read_bytes().splitlines()]
    if len(records) != meta["requests"] or any(r["status"] != "success" for r in records):
        raise ValueError("missing successful completion")
    hit, = (r for r in records if r["request_id"] == row["request_id"])
    if (hit["usage"]["completion_tokens"], hit["usage"]["prompt_tokens"]) != (
            row["max_tokens"], row["input_tokens"]):
        raise ValueError("request length mismatch")
    return dict(replay=replay.name, manifest_sha256=digest(manifest),
                replay_sha256=meta["protocol_sha256"]["replay.py"], main=hit["usage"],
                main_response_sha256=hashlib.sha256(
                    "".join(c["text"] for c in hit["chunks"]).encode()).hexdigest())


def classify(name):
    kind = kernel_type(name)
    if kind == "collective / transport":
        return "transport"
    if kind in ("attention", "MoE / matmul"):
        return "model"
    return "other"


def activity(kernels, start, end):
    by_kind = defaultdict(list)
    for a,b,k in kernels:
        if a < end and b > start:
            by_kind[k].append((max(start,a),min(end,b)))
    busy = union_ns(by_kind["transport"] + by_kind["model"] + by_kind["other"])
    compute = union_ns(by_kind["model"] + by_kind["other"])
    return dict(span_ms=(end-start)/1e6, transport_ms=union_ns(by_kind["transport"])/1e6,
                transport_only_ms=(busy-compute)/1e6, model_ms=union_ns(by_kind["model"])/1e6,
                other_ms=union_ns(by_kind["other"])/1e6, no_kernel_ms=(end-start-busy)/1e6)


def collect(label, paths, cards, uuids, out, aux_interval=None):
    local = out / label
    local.mkdir()
    lanes = defaultdict(list)
    collectives = defaultdict(list)
    for a,b,i,device,_,name in read_kineto(paths, local):
        if i != device:
            raise ValueError("trace device disagrees with rank")
        kind = classify(name)
        lanes[i].append((a,b,kind))
        if kind == "transport":
            collectives[i].append((a,b,name))
    if len(lanes) != 6 or min(len(collectives[i]) for i in range(6)) != 4*96:
        raise ValueError("expected four matching EP6 passes with 48 gather/scatter pairs")
    left = max(events[0][0] for events in lanes.values())
    right = min(max(b for _,b,_ in events) for events in lanes.values())
    if aux_interval:
        left,right = aux_interval
    if right <= left:
        raise ValueError("no common interval")
    passes, ranks, common = [], [], []
    for i, source in enumerate(paths):
        rank = dict(arm=label, rank=i, physical=cards[i], uuid=uuids[i])
        ranks.append(dict(**rank, source=str(source), sha256=digest(source),
                          total_kernels=len(lanes[i]), total_collectives=len(collectives[i])))
        common.append(dict(**rank, start_ns=left, end_ns=right, **activity(lanes[i],left,right)))
        for n in range(4):
            block = collectives[i][96*n:96*(n+1)]
            if not all(("AllGather" if j%2 == 0 else "ReduceScatter") in name
                       for j,(_,_,name) in enumerate(block)):
                raise ValueError(f"nonalternating collective sequence on rank {i}")
            a, b = block[0][0], block[-1][1]
            rows = dict(**rank, pass_index=n, start_ns=a, end_ns=b,
                        in_common_window_ms=union_ns(intersect([(a,b)],[(left,right)]))/1e6,
                        **activity(lanes[i],a,b))
            passes.append(rows)
    return ranks, common, passes


def main(args):
    root, out = args.runs, args.out
    primary = root / "A3-A4-matched-trace-input-01/solo-main.jsonl"
    paired = root / "A5-trace-plan/A5-trace-aligned.jsonl"
    main_row, = primary.read_bytes().splitlines()
    inputs = [request_check(root / args.solo, primary, main_row),
              request_check(root / args.dual, paired, main_row)]
    env = dict(s.split("=",1) for s in (root / args.service / "launch.env").read_text().splitlines())
    uuids = env["CUDA_VISIBLE_DEVICES"].split(",")
    cards = list(map(int,env["physical_cards"].split(",")))
    if env["layout"] != "ep6" or len(set(uuids)) != 6 or len(set(cards)) != 6:
        raise ValueError("expected six distinct physical ranks")
    ref = root / args.reference
    window = json.loads((ref / "overlap.json").read_text())
    with (ref / "physical-ranks.csv").open() as fp:
        previous = [row for row in csv.DictReader(fp) if row["group"] == "EP6"]
    if len(previous) != 6 or window["auxiliary_layout"] != "EP2":
        raise ValueError("expected an EP6/EP2 reference")
    out.mkdir(parents=True,exist_ok=False)
    rank_rows, common_rows, pass_rows, summary = [], [], [], {}
    for label, prefix in [("solo",args.solo),("dual",args.dual)]:
        trace = root / args.service / "trace"
        paths = [next(trace.glob(f"{prefix}_dp{i}_pp0_*.pt.trace.json.gz")) for i in range(6)]
        if len(list(trace.glob(f"{prefix}_*.pt.trace.json.gz"))) != 6:
            raise ValueError("expected exactly six rank traces")
        if label == "dual":
            for i,row in enumerate(previous):
                if (digest(paths[i]),uuids[i],cards[i]) != (row["sha256"],row["uuid"],int(row["physical"])):
                    raise ValueError("mismatched trace or physical rank")
        interval = (window["start_ns"],window["end_ns"]) if label == "dual" else None
        ranks, common, passes = collect(label, paths, cards, uuids, out, interval)
        rank_rows.extend(ranks)
        common_rows.extend(common)
        pass_rows.extend(passes)
        decode = [r for r in passes if r["pass_index"] >= 1]
        summary[label] = {k:median(r[k] for r in decode)
                          for k in ("span_ms","model_ms","transport_ms","transport_only_ms","no_kernel_ms")}
        summary[label]["pass_union_span_ms"] = [
            (max(r["end_ns"] for r in decode if r["pass_index"] == n)
             -min(r["start_ns"] for r in decode if r["pass_index"] == n))/1e6 for n in (1,2,3)]
    write_table(out/"physical-ranks.csv",rank_rows)
    write_table(out/"common.csv",common_rows)
    write_table(out/"passes.csv",pass_rows)
    result = dict(request_id=json.loads(main_row)["request_id"], clients=inputs,
                  service=args.service, metrics=summary,
                  scope="Per-rank interval from first AllGather to last ReduceScatter of 48 layers. "
                        "Medians over six ranks and three post-prefill passes. "
                        "pass_union_span_ms spans all ranks per pass. Auxiliary overlap uses original eight-rank window.",
                  auxiliary_overlap_ms=window["overlap"]["ep_transport_and_aux_ep_transport"]["union_ms"],
                  limits="One profiled pair. Rank placement and capture overhead can differ. "
                         "Transport kernels may include waits. Durations are neither isolated wire times nor clean serving rates.")
    (out/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--solo",default="A3-solo-main-trace-01")
    p.add_argument("--dual",default="A4-two-replica-trace-01")
    p.add_argument("--service",default="A3-ep6-graph-01")
    p.add_argument("--reference",default="A4-two-replica-kernel-timeline")
    main(p.parse_args())
