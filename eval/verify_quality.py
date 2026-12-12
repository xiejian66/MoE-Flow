"""Recompute the QA index and verify source responses, including transport-only retries."""
import argparse
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
import shlex
import tempfile
from types import SimpleNamespace

from full_quality import read_rows, retryable
import quality
from score import index, load
from verify_archive import package_path, ROOT


def check_retries(run, plan, kind, merged):
    """Rebuild the first complete response per question directly from each original attempt."""
    def good(record):
        return record.get("status")=="success" if kind=="client" else record.get("nll_sum") is not None

    job=run.parent/"quality-run.json"
    limit=json.loads(job.read_bytes())["config"]["max_transport_retries"] if job.exists() else None
    first=index(read_rows(run/f"{kind}.jsonl"))
    if first.keys()-plan.keys():
        raise ValueError(f"unknown primary request in {run}/{kind}")
    attempts=0
    for i,retry in enumerate(sorted(run.glob(f"retry-{kind}-*")),1):
        if limit is not None and i>limit:
            raise ValueError(f"retry limit exceeded at {retry}")
        if retry.name!=f"retry-{kind}-{i}":
            raise ValueError(f"nonconsecutive retries at {retry}")
        subset=index(load(retry/"manifest.jsonl"))
        needed=[k for k in plan if not good(first.get(k,{})) and retryable(first.get(k),kind)]
        if not needed or list(subset)!=needed:
            raise ValueError(f"retry cohort differs at {retry}")
        for rid,item in subset.items():
            if dict(item,arrival_offset_us=0)!=dict(plan[rid],arrival_offset_us=0):
                raise ValueError(f"retry changed the question at {retry}/{rid}")
        file=retry/("replay/client.jsonl" if kind=="client" else "nll.jsonl")
        batch=index(read_rows(file))
        if batch.keys()-subset.keys():
            raise ValueError(f"unexpected retry response at {retry}")
        attempts+=len(subset)
        first.update(batch)
    if first!=index(load(merged)):
        raise ValueError(f"merged {kind} differs from first complete attempt in {run}")
    return attempts


def verify(row, command, out):
    argv=shlex.split(command)
    if argv[:2]!=["python","eval/quality.py"] or argv[4]!="--nll" or argv[6]!="--rows":
        raise ValueError("unknown QA command")
    manifest,client,nll=map(package_path,(argv[2],argv[3],argv[5]))
    baseline=package_path(argv[argv.index("--base")+1]) if "--base" in argv else None
    source=package_path(row["scoring_source"])
    run=source.parent
    if manifest!=package_path(row["manifest"]) or client.parent!=run or nll.parent!=run:
        raise ValueError(f"QA command indexed to another source in {run}")
    digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
    if digest!=row["sha256"] or digest!=json.loads((run/"client-meta.json").read_bytes())["manifest_sha256"]:
        raise ValueError(f"QA manifest changed in {run}")
    plan=index(load(manifest))
    retries=0
    for kind,path in (("client",client),("nll",nll)):
        if path.name==f"{kind}-quality-merged.jsonl":
            retries+=check_retries(run,plan,kind,path)
        elif index(load(path)).keys()-plan.keys():
            raise ValueError(f"unplanned item in {path}")
    output=io.StringIO()
    with redirect_stdout(output):
        quality.main(SimpleNamespace(manifest=manifest,client=client,nll=nll,base=baseline,rows=out))
    new=json.loads(output.getvalue())
    old=json.loads(source.read_bytes())
    details=run/(source.stem+"-rows.jsonl")
    previous=index(load(details))
    current=index(load(out))
    problems=[]
    if previous.keys()!=current.keys():
        problems.append("ids")
    for rid in previous.keys() & current.keys():
        for key in previous[rid].keys() & current[rid].keys():
            if previous[rid][key]!=current[rid][key]:
                problems.append(f"{rid}.{key}")
    for key in sorted((new.keys() & old.keys()) - {"baseline_rows"}):
        if new[key]!=old[key]:
            problems.append(key)
    for key in sorted(new.keys() & row.keys()):
        if row[key]!=("" if new[key] is None else str(new[key])):
            problems.append("csv."+key)
    return dict(run_id=row["run_id"],split=row["split"],manifest_sha256=digest,
                questions_checked=len(current),observed_generations=new["questions_with_generation"],
                observed_nll=new["questions_with_nll"],reference_tokens=new["reference_tokens"],
                paired_questions=new.get("complete_paired_questions"),merged_transport_retry_requests=retries,
                generation_file=client.name,likelihood_file=nll.name,
                matched=not problems,discrepancies=" ".join(problems),source=row["scoring_source"])


def main(args):
    with (ROOT/"report/quality.csv").open(encoding="utf-8-sig") as f:
        records=[row for row in csv.DictReader(f) if not args.run or row["run_id"]==args.run]
    if not records:
        raise ValueError("no matching quality measurements")
    with (ROOT/"report/evidence-index.csv").open(encoding="utf-8-sig") as f:
        commands={r["run_id"]:r["recompute"] for r in csv.DictReader(f) if r["scope"].endswith(" QA")}
    with tempfile.TemporaryDirectory() as tmp:
        rows=[verify(r,commands[r["run_id"]],Path(tmp)/"rows.jsonl") for r in records]
    if args.out:
        with args.out.open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    failures={r["run_id"]:r["discrepancies"] for r in rows if not r["matched"]}
    print(json.dumps(dict(runs=len(rows),questions=sum(r["questions_checked"] for r in rows),
                          matched=len(rows)-len(failures),differences=failures)))
    return int(bool(failures))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--run")
    raise SystemExit(main(parser.parse_args()))
