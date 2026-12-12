"""Freeze communication-search predictions before looking at whole-model comparisons."""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


EDGES = [("native","C0"),("C0","C1"),("C0","C2"),("C2","C3"),("C1","C3")]


def main(a):
    raw = json.loads(a.batched.read_bytes())
    group = json.loads(a.native_api.read_bytes())
    if any(raw[k]!=group[k] for k in ("rows","runs","seed","uuid_order","steps","rounds")):
        raise ValueError("microbenchmark shape, physical devices, seed or budget differ")
    a.out.mkdir(parents=True,exist_ok=False)
    records = []
    for parent,child in EDGES:
        early = raw["median_ms"][child] - raw["median_ms"][parent]
        x,y = group["windows_ms"][parent],group["windows_ms"][child]
        diffs = [b-a for a,b in zip(x,y,strict=True)]
        wins = sum(d<0 for d in diffs)
        revised = "unresolved"
        if wins>=4 and statistics.median(diffs)<0:
            revised = "child"
        if sum(d>0 for d in diffs)>=4 and statistics.median(diffs)>0:
            revised = "parent"
        records.append(dict(parent=parent, child=child, batched_delta_ms=early,
                            baseline_vote="child" if early<0 else "parent" if early>0 else "unresolved",
                            same_path_median_paired_delta_ms=statistics.median(diffs),
                            same_path_child_wins=wins, same_path_n=len(diffs), revised_vote=revised))
    with (a.out/"predictions.csv").open("x",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    plan=dict(inputs={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (a.batched,a.native_api)},
              stage="after transport experiments and before PP model replays",
              baseline_rule="Pick the lower isolated CUDA/batched-NCCL median.",
              revised_rule="Use the model's native GroupCoordinator. Recommend a direction only for 4/5 or more paired windows of the same sign and a consistent median. Otherwise abstain.",
              test="Score all edges listed in 02 on fixed split mixed. Compare scheduled successes satisfying both SLOs, then the request-gap tail on a tie. Keep invalid replays, ties and quality failures separate.",
              budget_claim="Rules are evaluated offline and have different evidence costs. No equal-GPU-budget search comparison.")
    (a.out/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("batched",type=Path)
    p.add_argument("native_api",type=Path)
    p.add_argument("out",type=Path)
    main(p.parse_args())
