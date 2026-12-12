"""Build full-cohort completion curves without assigning a latency to failed requests."""
from bisect import bisect_right
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def outcomes(run, expected, manifest):
    engine = run/"assembled"
    score = json.loads((engine/"score.json").read_bytes())
    if (score["client_run_id"] != run.name or expected != score["planned"] or
            manifest != score["manifest_sha256"] or not score["matched_engine"] or not score["send_valid"]):
        raise ValueError(f"inconsistent score for {run.name}")
    planned = {}
    for line in (engine/"per-request.jsonl").read_bytes().splitlines():
        rec = json.loads(line)
        if rec["request_id"] in planned:
            raise ValueError("duplicate measured request")
        planned[rec["request_id"]] = rec["status"]
    if len(planned)!=expected:
        raise ValueError("wrong number of measured requests")
    times = {}
    with (run/"measure/replay/client.jsonl").open("rb") as source:
        for line in source:
            row=json.loads(line)
            rid=row["request_id"]
            if rid not in planned:
                continue  # preheating
            if rid in times or row["status"]!=planned[rid]:
                raise ValueError("unexpected client outcome")
            times[rid] = None
            if row["status"]=="success":
                if row.get("send_us") is None or row["end_us"]<row["send_us"]:
                    raise ValueError("incorrect completion time")
                times[rid] = row["end_us"]-row["send_us"]
    if times.keys()!=planned.keys() or sum(t is not None for t in times.values())!=score["success"]:
        raise ValueError("incomplete accounting of client responses")
    return times


def observations(run, expected, manifest):
    return sorted(t for t in outcomes(run,expected,manifest).values() if t is not None)


def compare(control, candidate):
    if not control or control.keys() != candidate.keys():
        raise ValueError("plans have different request IDs")
    values = dict(both=0,only_control=0,only_B=0,neither=0)
    for key, earlier in control.items():
        later = candidate[key]
        if earlier is not None:
            category = "both" if later is not None else "only_control"
        else:
            category = "only_B" if later is not None else "neither"
        values[category] += 1
    return values


def quantile(times, planned, fraction):
    rank = math.ceil(fraction*planned)
    return times[rank-1] if len(times)>=rank else None


def reconcile(content, contract_path, directory):
    if hashlib.sha256(contract_path.read_bytes()).hexdigest() != content["digest"]:
        raise ValueError("wrong completion curve contract")
    root = contract_path.parent.parent
    curves = {}
    ids = {}
    summary = []
    for item in content["data"]:
        rid = item["id"]
        if Path(rid).name!=rid or not rid.startswith(("formal-", "challenge-", "heldout-")):
            raise ValueError("invalid run id")
        ids[rid] = outcomes(root/rid,item["n"],item["manifest"])
        times = sorted(t for t in ids[rid].values() if t is not None)
        if rid in curves or len(times)!=item["ok"]:
            raise ValueError("duplicate or unverified completion curve")
        curves[rid] = times
        summary.append(dict(run_id=rid,profile=item["profile"],variant=item["v"],round=item["round"],
                            planned=item["n"],complete=len(times),missing=item["n"]-len(times),
                            median_us_all_planned=quantile(times,item["n"],.5),
                            p95_us_all_planned=quantile(times,item["n"],.95),
                            **{f"complete_by_{n}s":bisect_right(times,n*1000000) for n in (5,10,20,30,60,120)}))
    if not summary:
        raise ValueError("no selected measurements")
    with (directory/"planned-completions.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    content["curves"]=curves
    by_slot = {(item["profile"],item["round"],item["v"]):item for item in content["data"]}
    if len(by_slot)!=len(content["data"]):
        raise ValueError("duplicate layout in comparison")
    matched = []
    for item in content["data"]:
        if item["v"] == "B":
            continue
        b = by_slot.get((item["profile"],item["round"],"B"))
        if b:
            if item["manifest"]!=b["manifest"]:
                raise ValueError("different arrival manifest in paired comparison")
            matched.append(dict(control=item["v"],profile=item["profile"],round=item["round"],
                                parent=item["id"],candidate=b["id"],planned=item["n"],
                                **compare(ids[item["id"]],ids[b["id"]])))
    with (directory/"paired-deliveries.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=("control","profile","round","parent","candidate",
                                "planned","both","only_control","only_B","neither"))
        writer.writeheader()
        writer.writerows(matched)
    content["pairedDelivery"]=matched
