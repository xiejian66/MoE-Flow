"""Bind a native one-request routing capture to physical EP owners and W4 allocator observations."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
from statistics import median


def read(run, pattern):
    for path in sorted(run.glob(pattern)):
        with path.open(encoding="utf-8") as fp:
            for line in fp:
                if line.strip():
                    yield json.loads(line)


def address_map(run):
    env=dict(line.split("=",1) for line in (run/"launch.env").read_text().splitlines() if "=" in line)
    order=env["CUDA_VISIBLE_DEVICES"].split(",")
    indices={row[2]:int(row[1]) for row in csv.reader((run/"gpus.csv").read_text().splitlines(),
             skipinitialspace=True) if len(row)==6}
    cards=[indices[u] for u in order]
    if env["layout"]!=f"ep{len(cards)}" or len(set(cards))!=len(order):
        raise ValueError("inconsistent EP device list")
    if "physical_cards" in env and list(map(int,env["physical_cards"].split(",")))!=cards:
        raise ValueError("NVML index and launcher order disagree")
    owners={}
    result={}
    for row in read(run,"expert-map-*.jsonl"):
        rank=row["ep_rank"]
        pairs=[(int(a),int(b)) for a,b in re.findall(r"(\d+)->(\d+)",row["local_to_global"])]
        if (rank in result or row["ep_size"]!=len(order) or row["global"]!=128 or
                [a for a,b in pairs]!=list(range(row["local"]))):
            raise ValueError("inconsistent expert owner map")
        for a,b in pairs:
            if b in owners:
                raise ValueError("multiple owners for one global expert")
            owners[b]=(rank,a)
        result[rank]=dict(rank=rank,physical=cards[rank],uuid=order[rank],
                          placement=row["strategy"],expert_ids=[b for _,b in pairs])
    if set(owners)!=set(range(128)) or set(result)!=set(range(len(order))):
        raise ValueError("incomplete ownership")
    return owners,[result[rank] for rank in range(len(order))]


def repack_stats(records):
    valid=[r for r in records if r["consistent_endpoints"]]
    durations=[r["end_us"]-r["start_us"] for r in records]
    return dict(calls=len(records),consistent_endpoints=len(valid),
                median_instrumented_us=median(durations),
                largest_lifetime_peak_bytes=max(r["process_lifetime_peak_bytes"] for r in records),
                largest_reconstructed_peak_bytes=max((r["allocator_peak_bytes"] for r in valid),default=None),
                largest_transient_above_input_and_output_bytes=max((r["allocator_peak_bytes"]-
                    max(r["allocator_before_bytes"],r["allocator_after_bytes"]) for r in valid),default=None))


def audit(run):
    owners,lanes=address_map(run)
    probe=run.parent/(run.name+"-request")
    hist=json.loads((probe/"hist.json").read_bytes())
    n,layers,k=hist["routing_shape"]
    rows=hist["request_expert_M_by_actual_source_step"]
    if (layers,k)!=(48,8) or sum(r["request_rows"][1]-r["request_rows"][0] for r in rows)!=n:
        raise ValueError("mismatched routed token and step coverage")
    repacks=defaultdict(list)
    blocks={}
    for row in read(run,"w4-repack-*.jsonl"):
        repacks[row["device_uuid"].removeprefix("GPU-")].append(row)
    for row in read(run,"kv-blocks-*.jsonl"):
        blocks[row["device_uuid"].removeprefix("GPU-")]=row
    engine_log=(run/"serve.log").read_text(encoding="utf-8",errors="replace")
    final={int(rank):int(tokens.replace(",","")) for rank,tokens in re.findall(
        r"\(EngineCore_DP(\d+) pid=\d+\).*?GPU KV cache size: ([\d,]+) tokens",engine_log)}
    expected_repack="qwen-experts-w4" in (run/"command.txt").read_text()
    for lane,assignments in zip(lanes,hist["rank_expert_assignments_total"],strict=True):
        uid=lane["uuid"].removeprefix("GPU-")
        lane["top8_assignments"]=assignments
        lane["assignments_per_expert"]=assignments/len(lane["expert_ids"])
        lane["pre_warmup_kv_blocks"]=blocks[uid]["num_blocks"]
        lane["kv_tokens_after_warmup"]=final[lane["rank"]]
        if expected_repack:
            if not repacks[uid]:
                raise ValueError("W4 repack evidence missing")
            lane["repack"]=repack_stats(repacks[uid])
    examples=[]
    for t in hist.get("token_examples",[]):
        if t["ep_rank_per_expert"]!=[owners[e][0] for e in t["top8"]]:
            raise ValueError("sample token has inconsistent expert owners")
        examples.append(dict(**t,physical_per_expert=[lanes[owners[e][0]]["physical"] for e in t["top8"]],
                             local_expert_per_rank=[owners[e][1] for e in t["top8"]]))
    by_phase=defaultdict(Counter)
    zero=Counter()
    count=Counter()
    for r in rows:
        start,stop=r["request_rows"]
        phase="decode" if not r["prompt_rows"] else "prefill" if r["prompt_rows"]==stop-start else "mixed"
        h={int(m):freq for m,freq in r["histogram_M_over_layer_expert_pairs"].items()}
        if (sum(h.values())!=128*layers or sum(m*freq for m,freq in h.items())!=(stop-start)*layers*k or
                r["scheduled_requests_at_source"]!=1):
            raise ValueError("routed expert M does not describe a single isolated top-8 request")
        by_phase[phase].update(h)
        count[phase]+=1
        zero[phase]+=r["zero_rank_layer_pairs"]
    return dict(service=run.name,request=hist["request_id"],shape=hist["routing_shape"],
                total_top8_assignments=sum(lane["top8_assignments"] for lane in lanes),
                observed_max_to_min_total=hist["busiest_over_least"],owners=lanes,examples=examples,
                phases={phase:dict(source_steps=count[phase],zero_rank_layer_pairs=zero[phase],
                     rank_layer_pairs=count[phase]*layers*len(lanes),
                     M_histogram=dict(sorted(h.items()))) for phase,h in by_phase.items()},
                scope="One cold request. M counts routed logical activations before kernel padding. "
                      "Repack peaks are PyTorch allocator observations. Cache capacity is the post-warmup log value.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    result=audit(a.run)
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
        f.write("\n")
