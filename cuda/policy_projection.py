"""Audit a frozen C4 choice table against its timing windows and a real row histogram."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from select_wire import shape_key


def project(policy, sender):
    config=json.loads(policy.read_bytes())
    eligible=config["quality_runs"].keys()
    fixed=config["default"]
    hist=Counter(shape_key(r["row_runs"]) for r in map(json.loads,sender.read_bytes().splitlines())
                 if not r["reason"] and not r.get("warmup"))
    total=sum(hist.values())
    shapes=[]
    apparent=held=0
    covered=0
    actions=Counter()
    for item in config["sources"]:
        src=Path(item["source"])
        raw=src.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=item["sha256"]:
            raise ValueError(f"modified calibration source: {src}")
        rec=json.loads(raw)
        if rec["sample_sha256"]!=item["sample_sha256"]:
            raise ValueError("capture identity mismatch")
        key=shape_key(rec["runs"])
        windows=rec["windows_ms"]
        actual=config["choices"][key]
        n=len(windows[fixed])
        mid={m:median(windows[m]) for m in eligible}
        selected=min(eligible,key=lambda m:(mid[m],m!=fixed))
        if actual!=selected or any(len(windows[m])!=n for m in eligible):
            raise ValueError(f"policy or paired timing window mismatch on {key}")
        folds=[]
        for i in range(n):
            winner=min(eligible,key=lambda m:(median(v for j,v in enumerate(windows[m]) if j!=i),m!=fixed))
            folds.append(dict(held_window=i,choice=winner,saved_us_vs_fixed=1000*(windows[fixed][i]-windows[winner][i])))
        fitted=1000*(mid[fixed]-mid[actual])
        holdout=mean(r["saved_us_vs_fixed"] for r in folds)
        count=hist[key]
        actions[actual]+=count
        covered+=count
        apparent+=count*fitted
        held+=count*holdout
        shapes.append(dict(shape=key,observed_steps=count,choice=actual,fit_median_saved_us=fitted,
                           held_mean_saved_us=holdout,folds=folds))
    if len({r["shape"] for r in shapes})!=len(shapes):
        raise ValueError("multiple calibration files for the same shape require grouped leave-one-window-out")
    actions[fixed]+=total-covered
    return dict(policy=str(policy),policy_sha256=hashlib.sha256(policy.read_bytes()).hexdigest(),
                assumed_row_distribution=str(sender),steps=total,calibrated_key_steps=covered,
                unknown_key_steps=total-covered,projected_actions=actions,shapes=shapes,
                apparent_saved_us_per_step=apparent/total,held_window_saved_us_per_step=held/total,
                scope="GroupCoordinator wall-time projection only, excluding policy lookup and model scheduling; unknown shapes take the fixed parent.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("policy","sender","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(project(a.policy,a.sender),indent=2)+"\n",encoding="utf8")
