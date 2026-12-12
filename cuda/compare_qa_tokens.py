"""Check exact emitted token IDs on the matched auxiliary-only natural QA wave."""
import argparse
import hashlib
import json
from pathlib import Path


def read_run(client,engine):
    audit=json.loads((client/"aux-routes.json").read_bytes())
    if not audit["matched"] or audit["wrong_replica"] or audit["missing"]:
        raise ValueError(f"auxiliary routing could not be confirmed in {client}")
    quality={}
    for line in (client/"quality-rows.jsonl").read_text(encoding="utf8").splitlines():
        row=json.loads(line)
        rid=row["request_id"]
        if rid in quality or row["status"]!="success":
            raise ValueError(f"incomplete or duplicate natural generation: {rid}")
        quality[rid]=row
    found={}
    for path in engine.glob("tokens-*.jsonl"):
        with path.open(encoding="utf8") as f:
            for line in f:
                rec=json.loads(line)
                rid=rec["request_id"]
                if rid in quality and audit["start_us"]<=rec["server_end_us"]<=audit["stop_us"]:
                    if rid in found or quality[rid]["input_tokens"]!=rec["prompt_tokens"]:
                        raise ValueError(f"ambiguous server generation: {rid}")
                    found[rid]=rec
    if found.keys()!=quality.keys():
        raise ValueError(f"missing server generations: {sorted(quality.keys()-found.keys())}")
    return quality,found


def digest(ids):
    return hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()


def compare(left,right):
    qa,sa=read_run(*left)
    qb,sb=read_run(*right)
    if qa.keys()!=qb.keys():
        raise ValueError("the two auxiliary QA runs have different IDs")
    rows=[]
    for rid,q in qa.items():
        other=qb[rid]
        if any(q[key]!=other[key] for key in ("doc_id","prefix_sha256","answer_ids","n_ref","input_tokens")):
            raise ValueError(f"inputs or teacher-forced token IDs changed: {rid}")
        a,b=sa[rid]["token_ids"],sb[rid]["token_ids"]
        n=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
        rows.append(dict(request_id=rid,doc_id=q["doc_id"],left_tokens=len(a),right_tokens=len(b),
                         same_ids=a==b,same_finish=sa[rid]["finish_reason"]==sb[rid]["finish_reason"],
                         same_text=q["prediction"]==other["prediction"],common_prefix_tokens=n,
                         first_differing_ids=([a[n:n+1],b[n:n+1]] if a!=b else None),
                         sha256=[digest(a),digest(b)],delta_nll_sum=other["nll_sum"]-q["nll_sum"]))
    return dict(left=[str(p) for p in left],right=[str(p) for p in right],questions=len(rows),
                exact_token_sequences=sum(r["same_ids"] for r in rows),
                exact_texts=sum(r["same_text"] for r in rows),equal_terminations=sum(r["same_finish"] for r in rows),rows=rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--left",type=Path,nargs=2,metavar=("CLIENT_RUN","PP_ENGINE_RUN"),required=True)
    cli.add_argument("--right",type=Path,nargs=2,metavar=("CLIENT_RUN","PP_ENGINE_RUN"),required=True)
    a=cli.parse_args()
    print(json.dumps(compare(a.left,a.right),indent=2,ensure_ascii=False))
