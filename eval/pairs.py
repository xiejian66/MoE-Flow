"""Compare each formal round with A1, A2 and any additional frozen simple control."""
import argparse
import csv
import json
import statistics
from pathlib import Path

ORDER = [["A1","A2","B"],["A2","B","A1"],["B","A1","A2"]]
METRICS=["goodput_rps","pass_ratio","output_tokens_s","p95_tpot_us","p95_of_request_itl_p95_us",
         "p95_of_request_chunk_p95_us","short_p95_ttft_us","long_p95_ttft_us"]


def main(a):
    if a.index.is_dir():
        contract=json.loads((a.index/"contract.json").read_text(encoding="utf8"))
        controls=list(contract.get("simple_controls",{}))
        journal=[json.loads(l) for l in (a.index/"results.jsonl").read_text(encoding="utf8").splitlines()]
        records=[dict(round=r["round"],variant=r["label"],score=a.index.parent/r["run_id"]/"assembled/score.json")
                 for r in journal if r.get("send_valid") and r.get("matched_engine")]
    else:
        with a.index.open(encoding="utf-8-sig") as f:
            records=list(csv.DictReader(f))
        controls=list(dict.fromkeys(r["variant"] for r in records if r["variant"] not in ("A1","A2","B")))
    competitors=["A1","A2",*controls]
    paired=[]
    incomplete=[]
    for round_id,required in enumerate(ORDER,1):
        batch=[r for r in records if int(r["round"])==round_id]
        if not batch:
            incomplete.append(round_id)
            continue
        if [r["variant"] for r in batch]!=[*required,*controls]:
            raise ValueError(f"unexpected order or missing variant in round {round_id}")
        scores={r["variant"]:json.loads(Path(r["score"]).read_text(encoding="utf8")) for r in batch}
        rules=("manifest_sha256","window_duration_s","window_start_s","clock","planned")
        for k in rules:
            if len({s[k] for s in scores.values()})!=1:
                raise ValueError(f"unmatched {k} in round {round_id}")
        for s in scores.values():
            if s["workload"]!="formal" or s["window_duration_s"]<600 or not s["send_valid"] or not s.get("matched_engine"):
                raise ValueError(f"incomplete/invalid measurements in round {round_id}")
        for competitor in competitors:
            b=scores["B"]
            other=scores[competitor]
            for k in METRICS:
                vb,vo=b.get(k),other.get(k)
                entry={"round":round_id,"competitor":competitor,"metric":k,"B":vb,"baseline":vo,
                       "delta":vb-vo if vb is not None and vo is not None else None,
                       "B_run_id":b.get("client_run_id"),"baseline_run_id":other.get("client_run_id"),
                       "B_queue_stable":b.get("queue",{}).get("stable"),"baseline_queue_stable":other.get("queue",{}).get("stable"),
                       "B_drained":b.get("drain_confirmed"),"baseline_drained":other.get("drain_confirmed"),
                       "clock_bound_delta_low":None,"clock_bound_delta_high":None}
                if k=="output_tokens_s":
                    low_b,high_b=b.get("output_rate_bounds_tps",[None,None])
                    low_o,high_o=other.get("output_rate_bounds_tps",[None,None])
                    if low_b is not None and high_o is not None:
                        entry["clock_bound_delta_low"]=low_b-high_o
                    if high_b is not None and low_o is not None:
                        entry["clock_bound_delta_high"]=high_b-low_o
                paired.append(entry)
    if not paired:
        raise ValueError("no complete rounds")
    with a.out.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(paired[0]))
        w.writeheader()
        w.writerows(paired)
    for competitor in competitors:
        for k in METRICS:
            deltas=[r["delta"] for r in paired if r["metric"]==k and r["competitor"]==competitor and r["delta"] is not None]
            if deltas:
                print(json.dumps({"competitor":competitor,"metric":k,"n":len(deltas),"median_paired_delta":statistics.median(deltas),
                                  "range":[min(deltas),max(deltas)],"rounds_missing":incomplete}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("index",type=Path,help="paired-<contract>/ directory, or CSV in execution order with round,variant,score columns")
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())
