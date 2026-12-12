"""Find observed token stalls and coincident work on each DP rank (host event time)."""
import argparse
import bisect
import json
from collections import defaultdict
from pathlib import Path

from score import load


def main(a):
    steps=sorted(load(a.assembled/"steps.jsonl"), key=lambda row:row["server_us"])
    times=[r["server_us"] for r in steps]
    gaps=[]
    for r in load(a.assembled/"tokens.jsonl"):
        for i,(t1,t2) in enumerate(zip(r["token_times_us"],r["token_times_us"][1:]),1):
            gaps.append((t2-t1,r["request_id"],i,t1,t2))
    for dur,rid,token_ix,start,end in sorted(gaps,reverse=True)[:a.top]:
        subset=steps[bisect.bisect_left(times,start):bisect.bisect_left(times,end)]
        by_rank=defaultdict(lambda:{"steps":0,"prefill_rows":0,"decode_rows":0,"peak_waiting":0})
        for s in subset:
            d=by_rank[(s["replica"],s["pid"])]
            d["steps"]+=1
            d["prefill_rows"]+=s["prefill_rows"]
            d["decode_rows"]+=s["decode_rows"]
            d["peak_waiting"]=max(d["peak_waiting"],s["waiting"])
        print(json.dumps({"request_id":rid,"token_index_0based":token_ix,"gap_us":dur,
                          "start_us":start,"stop_us":end,
                          "coincident_scheduler_activity":[dict(replica=k[0],pid=k[1],**v) for k,v in by_rank.items()]}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("assembled",type=Path)
    p.add_argument("--top",type=int,default=10)
    main(p.parse_args())
