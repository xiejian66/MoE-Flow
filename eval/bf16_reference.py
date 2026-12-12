"""Pair existing development and validation quality runs with exactly matching original-BF16 input manifests."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from quality_strata import compare as compare_strata, write_table


def compare(baselines, output):
    matches = {}
    for base in baselines:
        meta = json.loads((base/"client-meta.json").read_text())
        digest = meta["manifest_sha256"]
        if digest in matches:
            raise ValueError("supply one explicitly selected BF16 reference per input cohort")
        matches[digest] = base
    output.mkdir(parents=True,exist_ok=True)
    summary, strata = [], []
    for score_path in sorted(Path("runs").glob("*/quality.json")):
        source = score_path.parent
        if not score_path.stat().st_size or not (source/"client-meta.json").is_file():
            continue
        meta = json.loads((source/"client-meta.json").read_text())
        digest = meta["manifest_sha256"]
        if digest not in matches or source.resolve() == matches[digest].resolve():
            continue
        plan = Path(meta["command"][1])
        if hashlib.sha256(plan.read_bytes()).hexdigest() != digest:
            raise ValueError(f"changed input plan: {plan}")
        if "validation-input-v1" not in plan.parts and "client-input-v1" not in plan.parts:
            raise ValueError(f"expected development or validation cohort: {plan}")
        base = matches[digest]
        dest = output/source.name
        dest.mkdir(exist_ok=True)
        nll = source/"nll.jsonl"
        if (source/"nll-retry1.jsonl").is_file():
            nll = source/"nll-retry1.jsonl"
        command = [sys.executable, "eval/quality.py", str(plan), str(source/"client.jsonl"),
                   "--nll", str(nll), "--base", str(base/"quality-rows.jsonl"),
                   "--rows", str(dest/"quality-paired-rows.jsonl")]
        (dest/"command.json").write_text(json.dumps(command,ensure_ascii=False)+"\n")
        with (dest/"quality-paired.json").open("w") as f:
            subprocess.run(command,stdout=f,check=True)
        q = json.loads((dest/"quality-paired.json").read_text())
        for row in compare_strata(base/"quality-rows.jsonl",dest/"quality-paired-rows.jsonl"):
            strata.append(dict(baseline=base.name,candidate=source.name,manifest=str(plan),**row,
                               source=str(dest/"quality-paired-rows.jsonl")))
        intervals = q.get("paired_delta_95pct_document_bootstrap",{})
        summary.append(dict(split="validation" if "validation-input-v1" in plan.parts else "development",
            baseline=base.name,candidate=source.name,manifest=str(plan),sha256=digest,questions=q["questions"],documents=q["documents"],
            complete_pairs=q["complete_paired_questions"],delta_f1=q.get("delta_f1_points"),
            delta_nll=q.get("delta_nll_nat_per_token"),f1_ci=intervals.get("f1"),nll_ci=intervals.get("nll_nats_per_token"),
            within_point_tolerances=q.get("within_point_tolerances"),scoring_source=str(dest/"quality-paired.json")))
    if summary:
        write_table(strata,output/"length-pairs.csv")
        with (output/"summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=summary[0])
            writer.writeheader()
            writer.writerows(summary)
    print(json.dumps({"matched_runs":len(summary),"baseline_cohorts":len(matches)}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("baselines",nargs="+",type=Path)
    args=parser.parse_args()
    compare(args.baselines,args.out)
