"""Paired eight-stream development manifests for short and long PP2 decode contexts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"client"),str(ROOT/"gateway")]
from manifest import Chat, DEFAULT, doc_id, section
from serve import Replica, static_replica


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    chat=Chat(DEFAULT/"tokenizer")
    replicas=[Replica("main",18101,3),Replica("aux",18102,1)]
    docs={}
    for line in (DEFAULT/"data/multifieldqa_zh.jsonl").read_text(encoding="utf-8").splitlines():
        row=json.loads(line)
        key=doc_id(row["context"])
        if section(key)!="development" or key in docs:
            continue
        context=chat.encode(row["context"])
        if len(context)>4200:
            docs[key]=(row,context)
        if len(docs)==8:
            break
    if len(docs)!=8:
        raise ValueError("expected eight distinct long development documents")
    manifests={}
    for target in (128,4096):
        path=out/f"ctx-{target}.jsonl"
        metadata=[]
        with path.open("x",encoding="utf-8",newline="\n") as f:
            for i,(key,(doc,context)) in enumerate(docs.items()):
                nonce=0
                while True:
                    rid=f"k0-aux-pair-{i}-{nonce}"
                    if static_replica(replicas,rid).name=="aux":
                        break
                    nonce+=1
                messages,ids,_=chat.fit(context,doc["input"],target)
                if not target-3<=len(ids)<=target:
                    raise ValueError(f"rendered prompt outside target tolerance: {len(ids)}")
                row=dict(request_id=rid,doc_id=key,messages=messages,input_tokens=len(ids),
                         input_target=target,max_tokens=512,ignore_eos=True,arrival_offset_us=0)
                print(json.dumps(row,ensure_ascii=False,separators=(",",":")),file=f)
                metadata.append([rid,key,len(ids)])
        manifests[str(target)]={"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"rows":metadata}
    (out/"manifests.json").write_text(json.dumps(manifests,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    main(p.parse_args().out)
