"""Build length-stratified results strictly from completed quality runs, with no new model calls."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

from quality_strata import compare

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"report"))
from frozen_index import quality_rows


def write(path,fields,rows):
    temp=path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def build(runs,out):
    strata,losses=[],[]
    seen=set()
    for row in quality_rows(runs):
        if not row["baseline"]:
            continue
        keys=("contract_sha256","baseline","candidate","split","primary","manifest_sha256")
        identity={k:row[k] for k in keys}
        key=tuple(identity.values())
        if key in seen:
            raise ValueError(f"duplicate frozen comparison: {key}")
        seen.add(key)
        source=runs.parent/row["source"]
        split=row["split"]
        before=runs/row["baseline"]/split/"quality-rows.jsonl"
        after=source.parent/split/("paired-rows.jsonl" if source.name=="quality-comparison.json" else "quality-rows.jsonl")
        q=json.loads(source.read_bytes())["by_split"][split]
        for bucket in compare(before,after):
            if bucket["axis"]=="all":
                for field,expected in (("delta_f1",row["delta_f1"]),("delta_nll",row["delta_nll"]),
                                       ("questions",row["questions"]),("complete_pairs",row["complete_pairs"])):
                    actual=bucket[field]
                    if actual!=expected and (None in (actual,expected) or not math.isclose(actual,expected,abs_tol=1e-10)):
                        raise ValueError(f"length strata mismatch for {field} in {source}")
            strata.append({**identity,**bucket,"base_source":before.relative_to(runs.parent).as_posix(),
                           "paired_source":after.relative_to(runs.parent).as_posix()})
        for loss in q.get("largest_long_reference_f1_losses",[]):
            if loss["delta_f1"]>=0:
                continue
            losses.append({**identity,**{k:loss[k] for k in ("request_id","doc_id","answer_tokens","delta_f1",
                "kept_context_tokens","source_context_tokens")},"source":row["source"]})
    if not strata:
        raise ValueError("no completed paired quality collections")
    out.mkdir(parents=True,exist_ok=True)
    write(out/"frozen-quality-strata.csv",list(strata[0]),strata)
    write(out/"frozen-quality-losses.csv",[*keys,"request_id","doc_id","answer_tokens","delta_f1",
          "kept_context_tokens","source_context_tokens","source"],losses)
    return dict(comparison_splits=len(seen),buckets=len(strata),loss_examples=len(losses))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"report")
    print(json.dumps(build(ROOT/"runs",p.parse_args().out)))
