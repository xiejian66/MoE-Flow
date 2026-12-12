"""Select documents with generation and NLL assigned to PP2 under the static router."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"gateway"))
from serve import Replica, static_replica


def main(a):
    replicas=[Replica("main",18101,3),Replica("aux",18102,1)]
    source=[json.loads(l) for l in a.source.read_text().splitlines()]
    if any(not r["request_id"].startswith(a.split+"-qa-") for r in source):
        raise ValueError(f"expected {a.split} QA split")
    excluded=set()
    if a.exclude:
        excluded={json.loads(l)["doc_id"] for l in a.exclude.read_text().splitlines()}
    reference_counts={}
    if a.longest_reference:
        from manifest import Chat,DEFAULT
        chat=Chat(DEFAULT/"tokenizer")
        reference_counts={r["sample_id"]:len(chat.encode(r["answers"][0])) for r in source}
        source.sort(key=lambda r:(-reference_counts[r["sample_id"]],r["sample_id"]))
    selected=[]
    seen=set()
    for r in source:
        if r["doc_id"] in seen or r["doc_id"] in excluded or (not a.longest_reference and r["input_tokens"]<2049):
            continue
        nonce=0
        while True:
            tag="dev" if a.split=="development" else "validation"
            rid=f"aux-{tag}-{r['sample_id']}-{nonce}"
            if all(static_replica(replicas,k).name=="aux" for k in (rid,rid+"-nll")):
                break
            nonce+=1
        # The original prompt, reference, token digest and output cap are copied exactly.
        selected.append(dict(r,request_id=rid,source_request_id=r["request_id"],arrival_offset_us=len(selected)*2_000_000))
        if a.longest_reference:
            selected[-1]["selection_reference_tokens"]=reference_counts[r["sample_id"]]
        seen.add(r["doc_id"])
        if len(selected)==a.count:
            break
    if len(selected)<a.count:
        raise ValueError("not enough distinct long development documents")
    with a.out.open("x") as f:
        for r in selected:
            print(json.dumps(r,ensure_ascii=False,separators=(",",":")),file=f)
    print(json.dumps({"documents":len(seen),"requests":len(selected),"source_sha256":hashlib.sha256(a.source.read_bytes()).hexdigest(),
                      "source_questions":len(source),"excluded_documents":len(excluded),
                      "longest_source_reference_tokens":max(reference_counts.values(),default=None),
                      "selected_reference_tokens":[r["selection_reference_tokens"] for r in selected] if a.longest_reference else None,
                      "excluded_manifest_sha256":hashlib.sha256(a.exclude.read_bytes()).hexdigest() if a.exclude else None,
                      "output_sha256":hashlib.sha256(a.out.read_bytes()).hexdigest(),
                      "min_input_tokens":min(r["input_tokens"] for r in selected),
                      "max_input_tokens":max(r["input_tokens"] for r in selected)}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--split",choices=["development","validation"],default="development")
    p.add_argument("--count",type=int,default=12)
    p.add_argument("--longest-reference",action="store_true",help="rank by canonical reference token count, deduplicate documents")
    p.add_argument("--exclude",type=Path,help="require documents disjoint from this existing development QA manifest")
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())
