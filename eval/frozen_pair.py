"""Pair two frozen whole-model quality collections offline, reusing both original natural and teacher-forced outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def pair(inputs, base, candidate, destination):
    baseline=json.loads((base/"full-summary.json").read_text())
    child=json.loads((candidate/"full-summary.json").read_text())
    if baseline["config"]!=child["config"] or baseline["manifest_sha256"]!=child["manifest_sha256"]:
        raise ValueError("quality collections use different contracts or input manifests")
    destination.mkdir(parents=True,exist_ok=True)
    all_rows=[]
    splits={}
    for split in ("development","validation","holdout"):
        plan=inputs/(split+".jsonl")
        expected=child["manifest_sha256"][split]
        if hashlib.sha256(plan.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"{split} manifest changed")
        folder=destination/split
        folder.mkdir(exist_ok=True)
        ref=base/split/"quality-rows.jsonl"
        c=candidate/split
        argv=[sys.executable,"eval/quality.py",str(plan),str(c/"client-quality-merged.jsonl"),
              "--nll",str(c/"nll-quality-merged.jsonl"),"--base",str(ref),"--rows",str(folder/"paired-rows.jsonl")]
        with (folder/"paired.json").open("w") as f:
            subprocess.run(argv,stdout=f,check=True)
        (folder/"command.json").write_text(json.dumps(argv,ensure_ascii=False)+"\n")
        splits[split]=json.loads((folder/"paired.json").read_text())
        all_rows.extend(json.loads(l)["sample_id"] for l in (folder/"paired-rows.jsonl").read_text().splitlines())
    if len(all_rows)!=len(set(all_rows)) or len(all_rows)!=200:
        raise ValueError("expected exactly 200 unique question IDs")
    result=dict(baseline=str(base),candidate=str(candidate),contract_sha256=child["config"]["contract_sha256"],
                manifest_sha256=child["manifest_sha256"],primary_split="holdout",questions=200,
                complete_paired_questions=sum(s["complete_paired_questions"] for s in splits.values()),by_split=splits)
    (destination/"quality-comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"primary_split":"holdout","complete_paired_questions":result["complete_paired_questions"],
                      "holdout_delta_f1":splits["holdout"].get("delta_f1_points"),
                      "holdout_delta_nll":splits["holdout"].get("delta_nll_nat_per_token")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("inputs","baseline","candidate","destination"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    pair(a.inputs,a.baseline,a.candidate,a.destination)
