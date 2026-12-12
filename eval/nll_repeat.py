"""Verify the same auxiliary PID, reference suffix and HTTP body for an NLL repeat."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from score import index, load, rows_from, percentile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def audit(a):
    base=index(load(a.base/"nll.jsonl"))
    repeat=index(load(a.repeat/"nll.jsonl"))
    plan=index(load(a.manifest))
    if base.keys()!=plan.keys() or repeat.keys()!=plan.keys():
        raise ValueError("the three sets of planned reference answers differ")
    windows=[]
    for folder,begin,end in ((a.base,"clock-after.json","clock-quality-end.json"),
                             (a.repeat,"clock-before.json","clock-after.json")):
        windows.append((json.loads((folder/begin).read_text())["probes"][-1]["server_us"],
                        json.loads((folder/end).read_text())["probes"][0]["server_us"]))
    routes=[{} for _ in windows]
    pids=[{} for _ in windows]
    for route in rows_from(a.gateway):
        if route["event"]!="route":
            continue
        for i,(low,high) in enumerate(windows):
            if low<=route["server_us"]<=high:
                key=route["request_id"]
                if key in routes[i] or route["replica"]!="aux":
                    raise ValueError("overlap or different replica in repeat window")
                routes[i][key]=route
    for f in a.service.glob("tokens-*.jsonl"):
        for row in rows_from(f):
            for i,(low,high) in enumerate(windows):
                if low<=row["server_end_us"]<=high and row["request_id"] in routes[i]:
                    key=row["request_id"]
                    if key in pids[i]:
                        raise ValueError("duplicate completion in a teacher-forced run")
                    pids[i][key]=f.stem
    diffs=[]
    for rid,r in repeat.items():
        original=base[rid]
        key=rid+"-nll"
        if key not in pids[0] or pids[0][key]!=pids[1].get(key):
            raise ValueError(f"missing same-PID evidence for {key}")
        if r["engine_request_id"]!=original["engine_request_id"] or r["engine_request_id"]!=key:
            raise ValueError("external request ID mismatch")
        body=(a.repeat/"request-bodies"/r["request_bytes_file"]).read_bytes()
        content=json.loads(body)
        tokens=content["prompt"]
        n=r["answer_tokens"]
        if (digest(body)!=r["body_sha256"] or len(body)!=r["body_bytes"] or
            digest(json.dumps(tokens[:-n]).encode())!=plan[rid]["prompt_ids_sha256"] or
            plan[rid]["prompt_ids_sha256"]!=original["prefix_sha256"] or plan[rid]["prompt_ids_sha256"]!=r["prefix_sha256"] or
            tokens[-n:]!=original["answer_ids"] or tokens[-n:]!=r["answer_ids"] or
            len(original["reference_logprobs"])!=n or len(r["reference_logprobs"])!=n or
            any(routes[i][key]["input_tokens"]!=len(tokens) for i in (0,1)) or
            (original.get("body_sha256") and original["body_sha256"]!=r["body_sha256"])):
            raise ValueError(f"request/likelihood identity mismatch: {rid}")
        for i,(token,x,y) in enumerate(zip(tokens[-n:],original["reference_logprobs"],r["reference_logprobs"])):
            diffs.append(dict(request_id=rid,engine_request_id=key,pid_log=pids[0][key],token_index=i,token_id=token,
                              base_reference_nll=-x,repeat_reference_nll=-y,delta_nll=x-y,repeat_body_sha256=r["body_sha256"]))
    with (a.repeat/"reference-token-differences.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(diffs[0]))
        writer.writeheader()
        writer.writerows(diffs)
    values=[r["delta_nll"] for r in diffs]
    summary=dict(questions=len(plan),reference_tokens=len(values),mean_delta_nats_per_token=sum(values)/len(values),
                 abs_delta_p95=percentile(list(map(abs,values))),max_abs_delta=max(map(abs,values)),
                 unequal_tokens=sum(v!=0 for v in values),same_api_process_logs=sorted({r["pid_log"] for r in diffs}),
                 routes_per_window=[len(d) for d in routes],original_saved_body_sha=sum(bool(r.get("body_sha256")) for r in base.values()),
                 verified_repeat_bodies=len(repeat),base=str(a.base),repeat=str(a.repeat),windows_server_us=windows)
    (a.repeat/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","base","repeat","gateway","service"):
        p.add_argument(name,type=Path)
    audit(p.parse_args())
