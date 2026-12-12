"""K0 observations from a server-clock-aligned run."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from score import load, percentile


def main(a):
    score=json.loads((a.run/"score.json").read_text())
    t0=score["server_start_us"]
    t1=t0+score["progress"]["window_us"]
    groups=defaultdict(list)
    for r in load(a.run/"steps.jsonl"):
        if t0<=r["server_us"]<t1:
            groups[(r["replica"],r["pid"])].append(r)
    rows=[]
    for (layout,pid),rs in sorted(groups.items()):
        rows.append({"replica":layout,"scheduler_pid":pid,"steps":len(rs),
                     "kv_usage_p95":percentile([r["kv_usage"] for r in rs]),
                     "kv_usage_peak":max(r["kv_usage"] for r in rs),
                     "preemptions":sum(r["preemptions"] for r in rs),
                     "peak_waiting":max(r["waiting"] for r in rs),
                     "peak_prefill_rows":max(r["prefill_rows"] for r in rs),
                     "peak_decode_rows":max(r["decode_rows"] for r in rs)})
    print(json.dumps({"server_start_us":t0,"server_stop_us":t1,"ranks":rows,
                      "max_kv_fraction":max((r["kv_usage_peak"] for r in rows),default=None),
                      "preemptions":sum(r["preemptions"] for r in rows)},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    main(p.parse_args())
