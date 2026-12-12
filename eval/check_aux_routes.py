"""Verify both generation and teacher-forced NLL reached the auxiliary replica."""
import argparse
import json
from pathlib import Path
from score import index,load,rows_from


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("--gateway-log",type=Path,required=True)
    p.add_argument("--expected-name",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    ids=index(load(a.manifest))
    expected=set(ids)|{rid+"-nll" for rid in ids}
    start=json.loads((a.run/"clock-before.json").read_text())["probes"][-1]["server_us"]
    end=json.loads((a.run/"clock-quality-end.json").read_text())["probes"][0]["server_us"]
    actual=index([r for r in rows_from(a.gateway_log) if r["event"]=="route" and r["request_id"] in expected
                  and start<=r["server_us"]<=end])
    wrong=[r["request_id"] for r in actual.values() if r["replica"]!=a.expected_name]
    missing=sorted(expected-actual.keys())
    results={"start_us":start,"stop_us":end,"expected_name":a.expected_name,"planned":len(expected),
             "observed":len(actual),"wrong_replica":wrong,"missing":missing,"matched":not(wrong or missing),
             "routes":list(actual.values())}
    a.out.write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n")
    if wrong or missing:
        raise ValueError("auxiliary routing validation failed")
