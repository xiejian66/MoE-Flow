"""Audit one warmup request that commits tokens across a measured window's start."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from score import index, load, percentile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"client"))
from manifest import Chat, DEFAULT


def multi_token_chunk(client, engine, tokenizer):
    ids=engine["token_ids"]
    chunks=client["chunks"]
    visible="".join(chunk["text"] for chunk in chunks)
    if tokenizer.decode(ids)!=visible:
        return None
    ends=defaultdict(list)
    for n in range(len(ids)+1):
        ends[tokenizer.decode(ids[:n])].append(n)
    prefix=""
    for i,chunk in enumerate(chunks):
        before=ends[prefix]
        prefix+=chunk["text"]
        after=ends[prefix]
        if len(before)==len(after)==1 and after[0]-before[0]>=2:
            a,b=before[0],after[0]
            return dict(chunk_index_0based=i,text=chunk["text"],visible_wsl_us=chunk["at_us"],
                        previous_visible_wsl_us=chunks[i-1]["at_us"] if i else None,
                        token_index_start_0based=a,token_ids=ids[a:b],commit_server_us=engine["token_times_us"][a:b],
                        method="unique matching decoded prefixes; whole visible output equals decoded engine IDs")


def example(a):
    plan=index(load(a.manifest))
    clients=index(load(a.replay/"client.jsonl"))
    engines=index(load(a.engine/"tokens.jsonl"))
    score=json.loads((a.engine/"score.json").read_text())
    left,right=score["start_edge"],score["stop_edge"]
    start=round(score["window_start_s"]*1e6)
    tokenizer=Chat(a.tokenizer).tokenizer
    for rid,p in plan.items():
        c=clients.get(rid,{})
        e=engines.get(rid,{})
        times=e.get("token_times_us",[])
        if (not times or not times[0]<left["lower_us"]<=left["upper_us"]<times[-1]
                or c.get("status")!="success" or p["arrival_offset_us"]>=start):
            continue
        chunk=multi_token_chunk(c,e,tokenizer)
        if not chunk:
            continue
        chunks=c["chunks"]
        gaps=[b["at_us"]-a["at_us"] for a,b in zip(chunks,chunks[1:])]
        return dict(run_id=score["client_run_id"],request_id=rid,manifest_sha256=score["manifest_sha256"],
                    planned_arrival_offset_us=p["arrival_offset_us"],measurement_start_offset_us=start,
                    in_slo_denominator=False,measured_arrivals=score["planned"],measured_passes=score["passes"],
                    send_wsl_us=c["send_us"],first_content_wsl_us=chunks[0]["at_us"],
                    ttft_us=chunks[0]["at_us"]-c["send_us"],visible_chunk_count=len(chunks),
                    within_request_p95_visible_gap_us=percentile(gaps),engine_token_count=len(times),
                    first_commit_server_us=times[0],last_commit_server_us=times[-1],
                    start_edge=left,stop_edge=right,
                    window_token_estimate=sum(left["estimate_us"]<=t<right["estimate_us"] for t in times),
                    window_token_bounds=[sum(left["upper_us"]<=t<right["lower_us"] for t in times),
                                         sum(left["lower_us"]<=t<right["upper_us"] for t in times)],
                    multi_token_visible_chunk=chunk)
    raise ValueError("no fully decoded output with a multi-token SSE event and a verified start crossing")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("replay",type=Path)
    p.add_argument("engine",type=Path)
    p.add_argument("--tokenizer",type=Path,default=DEFAULT/"tokenizer")
    print(json.dumps(example(p.parse_args()),indent=2,ensure_ascii=False))
