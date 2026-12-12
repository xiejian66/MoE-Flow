"""Evaluate each document split on the WSL client after the coordinator freezes the candidate."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from quality import aggregate, documents

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ops"))
from evidence_io import publish


def call(script,*args,out=None):
    subprocess.run([sys.executable,ROOT/script,*args],check=True,stdout=out)


def read_rows(path):
    if not path.is_file():
        return []
    rows=[]
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    if line.endswith(b"\n"):
                        raise
                    # Interrupted last write stays in the original evidence file.
    return rows


def retryable(row,kind):
    if row is None:
        return True
    if kind=="client" and (row.get("status")=="timeout" or
                          row.get("status")=="incomplete" and not row.get("done")):
        return True
    error=row.get("error","").split(":",1)[0]
    return error in {"TimeoutError","asyncio.TimeoutError","URLError","ConnectionResetError","BrokenPipeError",
                     "ConnectionRefusedError","ConnectionAbortedError","RemoteDisconnected","IncompleteRead",
                     "ClientOSError","ClientConnectionError","ClientConnectorError","ClientPayloadError","ServerDisconnectedError"}


def recover_quality(run, plan, rows, a):
    # Generation and likelihood retries are solely for quality, never SLO scoring.
    latest={}
    limits={"client":lambda r:r.get("status")=="success","nll":lambda r:r.get("nll_sum") is not None}
    for kind,good in limits.items():
        primary=run/("client.jsonl" if kind=="client" else "nll.jsonl")
        if kind=="client" and not run.exists():
            call("client/replay.py",plan,"--clock","raw","--model","qwen","--workload","quality",
                 "--timeout",str(a.timeout),"--out",run)
        if kind=="client" and (run/"client-meta.json").exists():
            meta=json.loads((run/"client-meta.json").read_text())
            if meta["manifest_sha256"]!=hashlib.sha256(plan.read_bytes()).hexdigest():
                raise ValueError("existing generation evidence belongs to another manifest")
        if kind=="nll" and not primary.exists():
            call("eval/nll.py",plan,"--model","qwen","--timeout",str(a.timeout),
                 "--workers",str(getattr(a,"nll_workers",1)),"--out",primary)
        results={r["request_id"]:r for r in read_rows(primary)}
        for attempt in range(1,a.quality_retries+1):
            missing=[row for row in rows if not good(results.get(row["request_id"],{})) and
                     retryable(results.get(row["request_id"]),kind)]
            if not missing:
                break
            dest=run/f"retry-{kind}-{attempt}"
            subset=dest/"manifest.jsonl"
            dest.mkdir(exist_ok=True)
            retry_plan = "".join(json.dumps(dict(row,arrival_offset_us=round(i*1e6/a.rps)),
                                            ensure_ascii=False)+"\n" for i,row in enumerate(missing))
            publish(subset,retry_plan.encode("utf8"))
            output=dest/"replay/client.jsonl" if kind=="client" else dest/"nll.jsonl"
            if kind=="client" and not output.parent.exists():
                call("client/replay.py",subset,"--clock","raw","--model","qwen","--workload","quality",
                     "--timeout",str(a.timeout),"--out",output.parent)
            if kind=="nll" and not output.exists():
                call("eval/nll.py",subset,"--model","qwen","--timeout",str(a.timeout),
                     "--workers",str(getattr(a,"nll_workers",1)),"--out",output)
            for rec in read_rows(output):
                if not good(results.get(rec["request_id"],{})):
                    results[rec["request_id"]]=rec
        merged=run/f"{kind}-quality-merged.jsonl"
        tmp=merged.with_suffix(".tmp")
        with tmp.open("w") as f:
            for row in rows:
                rid=row["request_id"]
                if rid in results:
                    print(json.dumps(results[rid],ensure_ascii=False),file=f)
        os.replace(tmp,merged)
        latest[kind]=merged
    return latest


def main(a):
    splits=["development","validation","holdout"]
    frozen=json.loads(a.contract.read_bytes())
    if not frozen.get("selection_sha256") or not frozen.get("sealed_at_utc") or not frozen.get("manifests"):
        raise ValueError("full QA requires the experiment contract bound to the sealed selection")
    a.nll_workers = frozen.get("server_budget", {}).get("nll_workers", 1)
    protocol={k:getattr(a,k) for k in ("input_cap","output_cap","rps","timeout","quality_retries")}
    if frozen.get("quality_protocol")!=protocol:
        raise ValueError(f"quality settings differ from the sealed protocol: requested {protocol}")
    for name in ("client/manifest.py","client/replay.py","eval/nll.py","eval/quality.py","eval/full_quality.py"):
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=frozen["local_sources_sha256"].get(name):
            raise ValueError(f"quality measurement source differs from the frozen contract: {name}")
    data_root=Path(os.environ.get("MOE_CLIENT_HOME",Path.home()/"moe-client"))
    for name in ("data/multifieldqa_zh.jsonl","tokenizer/tokenizer.json","tokenizer/tokenizer_config.json"):
        if hashlib.sha256((data_root/name).read_bytes()).hexdigest()!=frozen["client_data_sha256"].get(name):
            raise ValueError(f"quality data differs from the frozen contract: {name}")
    a.inputs.mkdir(parents=True,exist_ok=True)
    a.out.mkdir(parents=True,exist_ok=True)
    cfg={"contract_sha256":hashlib.sha256(a.contract.read_bytes()).hexdigest(),
         "input_cap":a.input_cap,"output_cap":a.output_cap,"rps":a.rps,"suite":"LongBench-multifieldqa_zh",
         "quality_retry_rule":"ordered missing or transport-incomplete only; first complete attempt",
         "max_transport_retries":a.quality_retries}
    contract=a.inputs/"quality-config.json"
    if contract.exists():
        if json.loads(contract.read_text())!=cfg:
            raise ValueError("configuration differs from the frozen input set")
    else:
        publish(contract,json.dumps(cfg,indent=2).encode())
    run_identity=a.out/"quality-run.json"
    identity=dict(config=cfg,base=str(a.base.resolve()) if a.base else None,timeout=a.timeout)
    if run_identity.exists() and json.loads(run_identity.read_text())!=identity:
        raise ValueError("incompatible quality run directory")
    if not run_identity.exists():
        publish(run_identity,json.dumps(identity,indent=2).encode())
    seen_docs=set()
    all_samples=set()
    by_split={}
    all_scored_rows=[]
    manifest_hashes={}
    for split in splits:
        plan=a.inputs/f"{split}.jsonl"
        if not plan.exists():
            with TemporaryDirectory(dir=a.inputs) as tmp:
                source=Path(tmp)/plan.name
                call("client/manifest.py","--split",split,"--mode","qa","--short-answer","--rps",str(a.rps),
                     "--input-cap",str(a.input_cap),"--output-cap",str(a.output_cap),"--out",source)
                publish(plan,source.read_bytes())
        rows=[json.loads(l) for l in plan.read_text().splitlines()]
        docs={r["doc_id"] for r in rows}
        ids={r["sample_id"] for r in rows}
        if len(ids)!=len(rows) or docs & seen_docs or ids & all_samples:
            raise ValueError("overlap within or across QA splits")
        seen_docs.update(docs)
        all_samples.update(ids)
        manifest_hashes[split]=hashlib.sha256(plan.read_bytes()).hexdigest()
        signature=a.inputs/f"{split}.sha256"
        if signature.exists() and signature.read_text().strip()!=manifest_hashes[split]:
            raise ValueError(f"frozen {split} input digest changed")
        if not signature.exists():
            publish(signature,(manifest_hashes[split]+"\n").encode())
        run=a.out/split
        latest=recover_quality(run,plan,rows,a)
        pair=["--base",a.base/split/"quality-rows.jsonl"] if a.base else []
        with (run/"quality.tmp").open("w") as f:
            call("eval/quality.py",plan,latest["client"],"--nll",latest["nll"],"--rows",run/"quality-rows.jsonl",*pair,out=f)
        os.replace(run/"quality.tmp",run/"quality.json")
        by_split[split]=json.loads((run/"quality.json").read_text())
        all_scored_rows.extend(read_rows(run/"quality-rows.jsonl"))
    if len(all_samples)!=200:
        raise ValueError(f"expected 200 unique items, found {len(all_samples)}")
    counts={k:sum(s[k] for s in by_split.values()) for k in ("questions_with_generation",
            "questions_with_nll","questions_with_generation_and_nll")}
    if a.base:
        counts["complete_paired_questions"]=sum(s["complete_paired_questions"] for s in by_split.values())
    publish(a.out/"full-summary.json",(json.dumps(
        dict(config=cfg,manifest_sha256=manifest_hashes,unique_questions=200,unique_documents=len(seen_docs),
             complete_observations=counts,all_200_observed=counts["questions_with_generation_and_nll"]==200,
             primary_split="holdout",all_splits=aggregate(documents(all_scored_rows)),by_split=by_split),ensure_ascii=False,indent=2)+"\n").encode("utf8"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contract",type=Path,required=True)
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--base",type=Path)
    p.add_argument("--input-cap",type=int,default=4096)
    p.add_argument("--output-cap",type=int,default=128)
    p.add_argument("--rps",type=float,default=.5)
    p.add_argument("--timeout",type=float,default=120)
    p.add_argument("--quality-retries",type=int,choices=[0,1,2],default=2)
    main(p.parse_args())
