"""Keep one replica's fixed request stream with the original whole-machine arrival times."""
import argparse
import hashlib
import json
from pathlib import Path
from serve import Replica, static_replica


def split(a):
    replicas=[Replica(name,0,int(weight)) for name,weight in (r.split(',') for r in a.replica)]
    if len({r.name for r in replicas})!=len(replicas) or any(r.weight<1 for r in replicas):
        raise ValueError("replica names must be distinct and weights positive")
    if a.keep not in [r.name for r in replicas]:
        raise ValueError("unknown target replica")
    counts={r.name:0 for r in replicas}
    with a.source.open("rb") as src, a.out.open("xb") as out:
        for line in src:
            r=json.loads(line)
            name=static_replica(replicas,r["request_id"]).name
            counts[name]+=1
            if name==a.keep:
                out.write(line)
    print(json.dumps(dict(per_replica=counts,kept=a.keep,
                          sha256=hashlib.sha256(a.out.read_bytes()).hexdigest())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--replica",action="append",required=True,help="name,static weight; preserve order")
    p.add_argument("--keep",required=True)
    split(p.parse_args())
