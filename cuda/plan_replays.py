"""Choose captured PP activations by actual native diagnostic shape frequency."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from select_wire import shape_key


def choose(directory, trace_dir=None, sample_dir=None):
    traces=list((trace_dir or directory/"pp-rows").glob("pp-0-*.jsonl"))
    if len(traces)!=1:
        raise ValueError(f"expected one sender trace, got {traces}")
    steps={}
    hist=Counter()
    for line in traces[0].read_text().splitlines():
        rec=json.loads(line)
        if rec["reason"] or not rec["row_runs"] or rec.get("warmup") or all(
                rid.startswith("_warmup_") for rid in rec.get("request_ids",[""])):
            continue
        pf=sum(n for n,flag in rec["row_runs"] if flag)
        dec=rec["logical_rows"]-pf
        phase="mixed" if pf and dec else "prefill" if pf else "decode"
        key=shape_key(rec["row_runs"])
        steps[rec["step"]]=(phase,key)
        hist[(phase,key)]+=1
    candidates=defaultdict(list)
    for path in (sample_dir or directory/"activations").glob("step-*.pt"):
        m=re.fullmatch(r"step-(\d+)-(prefill|mixed|decode)\.pt",path.name)
        if not m:
            continue
        step=int(m[1])
        phase,key=steps[step]
        if phase!=m[2]:
            raise ValueError(f"trace/capture phase disagreement for {path}")
        candidates[phase].append(dict(step=step,phase=phase,path=str(path),shape=key,
                                      native_frequency=hist[phase,key]))
    chosen=[]
    for phase in ("prefill","mixed","decode"):
        if not candidates[phase]:
            raise ValueError(f"missing actual {phase} activation")
        chosen.append(min(candidates[phase],key=lambda rec:(-rec["native_frequency"],rec["step"])))
    return dict(rule="within each phase take the most frequent captured shape in native diagnostics, then earliest step",
                trace=str(traces[0]),selected=chosen,candidates=dict(candidates))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    print(json.dumps(choose(parser.parse_args().run),indent=2))
