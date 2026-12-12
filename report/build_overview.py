"""Build an offline evidence viewer using only the locked evaluation records."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read_table(file):
    with file.open(encoding="utf-8-sig",newline="") as source:
        return list(csv.DictReader(source))


def number(value):
    return float(value) if value not in (None, "", "None") else None


def variant_name(rid):
    if not rid:
        return None
    if not rid.startswith("heldout-") or not rid.endswith("-t1-quality"):
        raise ValueError(f"unexpected quality identifier {rid}")
    return rid.split("-")[2]


def paired_effects(directory, data, rows):
    """Keep only same-slot comparisons against B and check full-window denominators."""
    expected={}
    for candidate in rows:
        if candidate["v"]!="B":
            continue
        for control in rows:
            if control["v"]=="B" or (control["profile"],control["round"])!=(candidate["profile"],candidate["round"]):
                continue
            expected[(control["id"],candidate["id"])]=(control,candidate)
    results=[]
    seen=set()
    for r in read_table(directory/"optimization-effects.csv"):
        key=(r["parent"],r["child"])
        if key not in expected:
            continue
        a,b=expected[key]
        n=int(r["same_lengths"])
        if (key in seen or int(r["planned"])!=a["n"] or a["n"]!=b["n"] or
                (int(r["parent_success"]),int(r["child_success"]))!=(a["ok"],b["ok"]) or
                not 0<=n<=min(a["ok"],b["ok"]) or
                any(data[rid]["manifest_sha256"]!=r["manifest_sha256"] for rid in key)):
            raise ValueError(f"inconsistent matched comparison {key}")
        seen.add(key)
        item=dict(id=b["id"],control=a["v"],common=n)
        for m in ("engine_gap","visible_gap","visible_first","visible_total","output"):
            value=number(r[m+"_pct"])
            if m!="output":
                obs=int(r[m+"_n"])
                wins=int(r[m+"_faster"])
                losses=int(r[m+"_slower"])
                if (not 0<=obs<=n or min(wins,losses)<0 or wins+losses>obs or
                        (obs==0 and value is not None)):
                    raise ValueError(f"invalid comparison counts {key} {m}")
                item[m]=dict(pct=value,n=obs,faster=wins,slower=losses)
            else:
                item[m]=dict(pct=value)
        results.append(item)
    if seen!=expected.keys():
        raise ValueError("missing matched performance comparison")
    return results


def attach_long_pair(content, directory):
    """Add a per-request view only for the complete registered second round."""
    path = directory / "round2-summary.json"
    csv_path = directory / "round2-requests.csv"
    if not path.exists() and not csv_path.exists():
        return
    stats = json.loads(path.read_bytes())
    if (stats["contract_sha256"] != content["digest"] or
            hashlib.sha256(csv_path.read_bytes()).hexdigest() != stats["requests_sha256"]):
        raise ValueError("stale second-round contract or request data")
    runs = [r for r in content["data"] if r["round"] == 2 and
            r["profile"] == "r2.5" and r["v"] in {"A2", "B"}]
    all_stats = stats["all"]
    if len(runs) != 2 or {r["v"] for r in runs} != {"A2", "B"}:
        raise ValueError("second-round timing rows missing")
    for r in runs:
        v = r["v"]
        if not (stats[v]["run"] == r["id"] and r["manifest"] == stats["manifest_sha256"]
                and r["ok"] == r["n"] == all_stats["count"] == 1550
                and r["p"] == all_stats[v+"_passes"]
                and r["client"] == all_stats["visible_gap"][v]["p95"]
                and r["engine"] == all_stats["engine_gap"][v]["p95"]):
            raise ValueError("wrong second-round identifiers, counts or intervals")
    pairs = read_table(csv_path)
    if len(pairs) != 1550 or len({p["request_id"] for p in pairs}) != len(pairs):
        raise ValueError("missing or repeated second-round request")
    points = []
    for i, p in enumerate(pairs):
        offset = float(p["offset_s"])
        if offset != i*4/10 or p["B_group"] not in ("main", "aux"):
            raise ValueError("unexpected schedule or group in second round")
        values = [int(p[v+"_"+k+"_us"]) for k in ("total", "server") for v in ("A2", "B")]
        if min(values) < 0 or any(values[j] - values[j+2] != int(p[v+"_other_us"])
                                  for j, v in enumerate(("A2", "B"))):
            raise ValueError("inconsistent request timing decomposition")
        points.append([p["request_id"], offset, p["B_group"], *values])
    tail = [x[1] for x in points if x[4] >= all_stats["total"]["B"]["p95"]]
    group = stats["B_tail"]
    if (not tail or (len(tail), tail[0], tail[-1]) != (group["count"], group["begin_s"], group["last_s"])
            or sum(x[4] < x[3] for x in points) != all_stats["total"]["faster"]
            or any(sorted(x[j] for x in points)[(95*len(points)-1)//100] != all_stats["total"][v]["p95"]
                   for j, v in ((3, "A2"), (4, "B")))):
        raise ValueError("summary does not describe the paired requests")
    content["longPair"] = dict(points=points, totals=all_stats["total"], tail=group,
                               routeGap=stats["B"]["route_max_gap_s"],
                               routePeak=stats["B"]["route_peak_per_s"])


def attach_admission(content, records):
    """Reconcile all four delivery stages with every selected long window."""
    expected = {r["id"]: r for r in content["data"] if r["profile"].startswith("r")}
    arrivals = {}
    for event in records:
        rid = event["run_id"]
        item = expected.get(rid)
        if item is None or rid in arrivals or event["contract_sha256"] != content["digest"]:
            raise ValueError("unregistered or duplicate admission record")
        n, routed, full, done, timely = (int(event[k]) for k in
            ("planned", "routed", "engine_full", "wsl_complete", "wsl_timely"))
        if ((item["v"], item["round"], item["n"], item["ok"], item["p"]) !=
                (event["variant"], int(event["round"]), n, done, timely)
                or not 0 <= timely <= done <= full <= routed <= n
                or int(event["not_routed"]) != n-routed
                or int(event["engine_full_wsl_incomplete"]) != full-done):
            raise ValueError("delivery counts disagree")
        arrivals[rid] = dict(route=routed, full=full,
                             pause=number(event["max_pause_in_admission_s"]))
    if set(arrivals) != set(expected):
        raise ValueError("missing long-window admission data")
    content["admission"] = arrivals


def attach_mixed(content, records):
    """Expose complete mixed pairs only, and check the partition against the score table."""
    source = {r["v"]:r for r in content["data"] if r["profile"]=="mixed" and r["v"] in ("A1","B")}
    if len(source)!=2 or any(r["ok"]!=r["n"] for r in source.values()):
        return
    a,b=source["A1"],source["B"]
    groups={}
    for record in records:
        key=record["bucket"]
        if (key in groups or (record["parent"],record["child"])!=(a["id"],b["id"])
                or record["manifest_sha256"]!=a["manifest"] or a["manifest"]!=b["manifest"]):
            raise ValueError("unexpected mixed comparison")
        row={k:int(record[k]) for k in ("n","main","aux","output_tokens","total_earlier","core_earlier")}
        if min(row.values())<0 or row["main"]+row["aux"]!=row["n"] or max(
                row["core_earlier"],row["total_earlier"])>row["n"] or row["n"]==0:
            raise ValueError("bad mixed cohort")
        for field in ("total","core","outside","first","decode"):
            row[field]=float(record[field+"_mean_saved_us"])/1e6
        if (abs(row["total"]-row["core"]-row["outside"])>1e-6
                or abs(row["core"]-row["first"]-row["decode"])>1e-6):
            raise ValueError("inconsistent timing decomposition")
        for field in ("total","core"):
            row[field+"_tail"]=[float(record[f"{side}_{field}_p95_us"])/1e6 for side in ("parent","child")]
        groups[key]=row
    if set(groups)!={"all","short","long"} or not a["n"]==b["n"]==groups["all"]["n"]:
        raise ValueError("incomplete mixed length breakdown")
    for key in ("n","main","aux","output_tokens","total_earlier","core_earlier"):
        if groups["all"][key] != groups["short"][key]+groups["long"][key]:
            raise ValueError("length cohorts do not partition the manifest")
    for field in ("total","core","outside","first","decode"):
        if abs(sum(groups[k]["n"]*groups[k][field] for k in ("short","long")) -
               groups["all"]["n"]*groups["all"][field])>1e-5:
            raise ValueError("length cohorts disagree with full mean")
    content["mixed"] = groups


def development_examples(directory):
    """Show the entire four-rate EP7 comparison separately from held-out trials."""
    overall={r["run_id"]:r for r in read_table(directory/"overall.csv")}
    checked={r["run_id"] for r in read_table(directory/"score-verification.csv") if r["matched"]=="True"}
    examples=[]
    for row in read_table(directory/"optimization-effects.csv"):
        if row["scope"]!="development" or row["change"]!="S1 vs A2" or float(row["window_s"])!=60:
            continue
        n=int(row["planned"])
        if n!=int(row["same_lengths"]):
            raise ValueError("expected fully paired short-window examples")
        sides=[]
        for side in ("parent","child"):
            rid=row[side]
            r=overall[rid]
            if (rid not in checked or r["phase"] or r["source"]!=row[side+"_source"]
                    or r["manifest_sha256"] != row["manifest_sha256"] or not r["offered_rps"]
                    or float(r["window_duration_s"])!=60 or float(r["offered_rps"])*60!=n
                    or {int(r[key]) for key in ("planned","success")}!={n}
                    or int(row[side+"_success"])!=n or int(row[side+"_passes"])!=int(r["passes"])):
                raise ValueError("inconsistent development replay")
            sides.append(dict(id=rid,source=r["source"]))
        metrics={}
        for metric in ("visible_first","visible_gap","visible_total","engine_gap","output"):
            suffix="" if metric=="output" else "_us"
            if suffix and int(row[metric+"_n"]) != n:
                raise ValueError("missing latency observations")
            before,after=(float(row[metric+"_"+side+suffix]) for side in ("before","after"))
            if before<=0 or abs((after/before-1)*100-float(row[metric+"_pct"]))>1e-6:
                raise ValueError("inconsistent change in development table")
            metrics[metric]=[before,after]
        examples.append(dict(rps=n/60,n=n,sides=sides,metrics=metrics,
                             faster=int(row["visible_total_faster"])))
    if sorted(r["rps"] for r in examples)!=[2.5,5,7.5,10]:
        raise ValueError("incomplete or repeated development comparison")
    return sorted(examples,key=lambda x:x["rps"])


def payload(directory, contract_path, allow_missing_quality=False):
    raw = contract_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    c = json.loads(raw)
    variants = {**c["variants"], **c["simple_controls"]}
    schedules = [r for r in read_table(directory/"frozen-schedule.csv") if r["contract_sha256"] == sha]
    accepted = {r["run_id"]:r for r in read_table(directory/"acceptance.csv") if r["contract_sha256"] == sha}
    data = {r["run_id"]:r for r in read_table(directory/"overall.csv") if r["contract_sha256"] == sha
            and r["selected"] == "True"}
    failed = [r for r in read_table(directory/"frozen-attempts.csv") if r["contract_sha256"] == sha
              and r["selected"] != "True"]
    rechecks = [r for r in failed if r.get("phase")=="transport_check"]
    budget = c.get("server_budget")
    omitted = []
    if budget:
        # The original grid remains in frozen-schedule.csv. A clock-limited report
        # must never relabel a missing measurement as a completed comparison.
        omitted = [r for r in schedules if r["status"]!="selected"]
        if any(r["status"] not in ("pending","unresolved") or r["selected_run_id"] for r in omitted):
            raise ValueError("unrecognized incomplete schedule entry")
        schedules = [r for r in schedules if r["status"]=="selected"]
    if not schedules or not all(r["status"]=="selected" for r in schedules):
        raise ValueError("the formal schedule is incomplete")
    if set(data) != {r["selected_run_id"] for r in schedules} or len(data) != len(schedules):
        raise ValueError("selected runs and schedule do not match")
    checks={r["run_id"] for r in read_table(directory/"score-verification.csv") if r["matched"]=="True"}
    recovery=[]
    for r in rechecks:
        if (r["run_id"] not in checks or r["variant"]!="B4" or r["selection_state"]!="diagnostic_only"
                or float(r["offered_rps"])!=10):
            raise ValueError("unverified or misplaced B4 diagnostic")
        recovery.append(dict(id=r["run_id"],attempt=int(r["attempt"]),source=r["source"],n=int(r["planned"]),
                             ok=int(r["success"]),gap=number(r["p95_of_request_chunk_p95_us"]),
                             engine=number(r["p95_of_request_itl_p95_us"]),lower=number(r["coverage_lower_k64"]),
                             complete=r["measurement_valid"]=="True",timely=int(r["passes"])))
    stages={r["run_id"]:r for r in read_table(directory/"formal-stages/delivery-stages.csv")}
    rows=[]
    for slot in schedules:
        rid = slot["selected_run_id"]
        r=data[rid]
        if (rid not in checks or r["variant"] != slot["variant"] or
                r["manifest_sha256"] != slot["manifest_sha256"]):
            raise ValueError(f"missing verification or contradictory selection for {rid}")
        steady = r["profile"] == "steady-decode"
        a = accepted.get(rid)
        if steady != bool(a) or (a and int(a["passed"]) != int(r["passes"])):
            raise ValueError(f"steady verification incomplete for {rid}")
        st=stages.get(rid,{})
        if st and (st["manifest_sha256"] != r["manifest_sha256"] or int(st["wsl_pass"])!=int(r["passes"])):
            raise ValueError(f"delivery data conflicts with window for {rid}")
        def stage_count(name):
            if not st or st.get(name+"_missing")==r["planned"]:
                return None
            return number(st.get(name+"_pass"))
        key=f"r{float(r['offered_rps']):g}" if steady else r["profile"]
        rows.append(dict(id=rid,v=r["variant"],profile=key,round=int(r["round"] or 1),manifest=slot["manifest_sha256"],
                         a=int(r["attempt"]), n=int(r["planned"]),ok=int(r["success"]),p=int(r["passes"]),
                         tps=number(r["output_tokens_s"]),speed=number(r["goodput_rps"]),
                         client=number(r["p95_of_request_chunk_p95_us"]),engine=number(r["p95_of_request_itl_p95_us"]),
                         short=number(r["short_p95_ttft_us"]),long=number(r["long_p95_ttft_us"]),
                         ep=stage_count("engine"),gp=stage_count("gateway"),
                         k64=number(r["coverage_lower_k64"]),k128=number(r["coverage_lower_k128"]),
                         k256=number(r["coverage_lower_k256"]),k90=number(r["progressing_k90_estimate"]),
                         stable=r["certified_queue_stable"]=="True",drained=r["drain_confirmed"]=="True",
                         levels=a["accepted"] if a else None,fails=a["failed_64"] if a else None,
                         source=r["source"]))
    quality=[]
    pair_path = directory/"frozen-quality-pairs.csv"
    pairs = [] if allow_missing_quality and budget and not pair_path.is_file() else read_table(pair_path)
    for q in pairs:
        if q["contract_sha256"] != sha or q["primary"] != "True":
            continue
        label=variant_name(q["candidate"])
        parent=variant_name(q["baseline"])
        if parent not in (None,"A0"):
            continue
        quality.append(dict(v=label,n=int(q["questions"]),docs=int(q["documents"]),
                            complete=int(q["complete_pairs"] or q["complete_observations"] or 0),
                            f1=number(q["f1"]),nll=number(q["nll"]),df1=number(q["delta_f1"]),
                            dnll=number(q["delta_nll"]),passQA=q["within_point_tolerances"]=="True",
                            source=q["source"]))
    targets = {"A0",*variants}
    scope = None
    if budget:
        targets = set(budget["quality_order"])
        if any(q["v"]=="A2" for q in quality):
            targets.add("A2")
        if not {"A0","A1","B"} <= targets:
            raise ValueError("incomplete central quality roster")
        scope = dict(missing=len(omitted),unresolved=sum(r["status"]=="unresolved" for r in omitted),
                     primary=sum(r["profile"]=="r2.5" for r in rows),
                     steady=sum(r["profile"].startswith("r") for r in rows),
                     expected=len(c["manifests"])*len(variants)+sum(map(len,c["high_load_repeats"]["order"])))
    roster = {q["v"] for q in quality}
    if allow_missing_quality and budget:
        scope["missingQuality"] = sorted(targets-roster)
        if quality and "A0" not in roster:
            raise ValueError("missing BF16 parent for quality rows")
    if len(quality) != len(roster) or not roster <= targets or (roster != targets and not (allow_missing_quality and budget)):
        raise ValueError("missing or duplicated BF16 comparison")
    return dict(digest=sha,variants={key:dict(layout=item["layout"],policy=item.get("policy","static"))
                                    for key,item in variants.items()},
                transport=c["wsl_transport"]["mode"],route=c["wsl_transport"].get("route","socks"),
                data=rows,quality=quality,scope=scope,
                effects=paired_effects(directory,data,rows),
                recovery=recovery,extras=len(failed)-len(recovery),registration=c["sealed_at_utc"])


def render(content):
    template=(HERE/"overview_template.html").read_text(encoding="utf8")
    text=json.dumps(content,separators=(",",":"),ensure_ascii=False,allow_nan=False)
    if template.count("__MOE_DATA__") != 1:
        raise ValueError("overview template changed")
    return template.replace("__MOE_DATA__",text.replace("<","\\u003c"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report",type=Path,default=HERE)
    cli.add_argument("--contract",type=Path,default=ROOT/"runs/frozen-01/contract.json")
    cli.add_argument("--allow-missing-quality", action="store_true",
                     help="Flag unmatched QA explicitly for a clock-limited study. All other checks still apply.")
    options=cli.parse_args()
    data=payload(options.report,options.contract,options.allow_missing_quality)
    from completions import reconcile
    reconcile(data,options.contract,options.report)
    attach_admission(data, read_table(options.report/"realized-load.csv"))
    attach_long_pair(data, options.report)
    data["examples"]=development_examples(options.report)
    attach_mixed(data,read_table(options.report/"mixed-by-length.csv")
                 if (options.report/"mixed-by-length.csv").is_file() else [])
    review=options.report/"quality-review.json"
    if review.exists():
        info=json.loads(review.read_bytes())
        if info["contract_sha256"]!=data["digest"]:
            raise ValueError("quality review uses a different selection")
        data["qaReview"]={k:[r for r in info[k] if r["split"]=="holdout"]
                          for k in ("observations","comparisons")}
    path=options.report/"结果总览.html"
    path.write_text(render(data),encoding="utf8")
    print(path, len(data["data"]), "timings,", len(data["quality"]), "quality rows")
