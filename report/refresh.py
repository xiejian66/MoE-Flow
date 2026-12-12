"""Refresh evidence tables from local raw run archives; repeat after each recovery."""
import csv
from decimal import Decimal
import hashlib
import json
import re
import shlex
from pathlib import Path
if __package__:
    from . import frozen_index, quality_cases
else:
    import frozen_index, quality_cases

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/"runs"
HERE=ROOT/"report"
FORMAL=re.compile(r"(?P<phase>formal|challenge)-(?P<digest>[0-9a-f]{8})-r(?P<round>\d+)-(?P<label>[A-Z][A-Z0-9]*)-t(?P<attempt>\d+)$")
HELDOUT=re.compile(r"heldout-(?P<digest>[0-9a-f]{8})-(?P<label>[A-Z][A-Z0-9]*)-t(?P<attempt>\d+)-(?P<profile>low|mixed|burst)$")
RECHECK=re.compile(r"(?P<label>B4)-recheck-(?P<digest>[0-9a-f]{8})-t(?P<attempt>[12])$")
LAYOUTS={"A0":"BF16 EP8","A1":"EP8","A2":"EP7","A3":"EP6","A4":"EP6+EP2","A5":"EP6+PP2","B4":"4×PP2"}


def read_contracts(root):
    contracts={}
    for prefix in ("paired","challenge"):
        for path in root.glob(prefix+"-*/contract.json"):
            raw=path.read_bytes()
            digest=hashlib.sha256(raw).hexdigest()
            if path.parent.name!=prefix+"-"+digest[:12]:
                raise ValueError(f"archive name differs from contract digest: {path}")
            contracts[digest[:8]]=(digest,json.loads(raw))
    for path in root.glob("heldout-*-t*/contract.json"):
        raw=path.read_bytes()
        digest=hashlib.sha256(raw).hexdigest()
        if path.parent.name.split("-")[1]!=digest[:8] or (path.parent/"contract.sha256").read_text().strip()!=digest:
            raise ValueError(f"archived held-out service contract identity differs: {path}")
        contracts[digest[:8]]=(digest,json.loads(raw))
    return contracts


def formal_fields(run_id, manifest_sha256, contracts):
    check=RECHECK.fullmatch(run_id)
    m=check or FORMAL.fullmatch(run_id) or HELDOUT.fullmatch(run_id)
    if not m:
        return {}
    profile=m.groupdict().get("profile")
    phase="transport_check" if check else "supplementary" if profile else m["phase"]
    round_number=None if profile or check else int(m["round"])
    digest,contract=contracts[m["digest"]]
    variants={**contract["variants"],**contract.get("simple_controls",{})}
    cfg=variants[m["label"]]
    if check:
        rate=10
        items=[s for s in contract["challenge_manifests"] if s["offered_rps"]==rate]
        if len(items)!=3 or len({s["sha256"] for s in items})!=1 or contract["extra_high_control"]["rate"]!=7.5:
            raise ValueError("unexpected B4 transport check")
        item=items[0]
    elif profile:
        item=contract["supplementary_manifests"][profile]
        protocol=contract["supplementary_workload_protocol"]
        rate=protocol["low_rps"] if profile=="low" else None
    else:
        item=contract["manifests" if phase=="formal" else "challenge_manifests"][round_number-1]
        rate=item["offered_rps"]
    if item["sha256"]!=manifest_sha256:
        raise ValueError(f"unexpected formal manifest for {run_id}")
    layout=cfg["layout"]
    summary={"layout":LAYOUTS.get(layout,layout),"policy":cfg.get("policy","static")}
    for field in ("weights","env","group_env","model","calibration"):
        if cfg.get(field):
            summary[field]=cfg[field]
    tag=f"{m['label']} {summary['layout']} ({summary['policy']}) / {digest[:8]}"
    return dict(phase="primary" if phase=="formal" else phase,profile=profile or "steady-decode",
                trace_target_rps=protocol["azure_mean_rps"] if profile=="mixed" else None,
                round=round_number,attempt=int(m["attempt"]),
                variant=m["label"],layout=layout,configuration=json.dumps(summary,ensure_ascii=False,sort_keys=True),
                capacity_group=tag,contract_sha256=digest,offered_rps=rate)


def table(name,columns,rows):
    with (HERE/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def archive_path(arg):
    """WSL writes absolute input paths for some frozen replays. Keep evidence commands portable."""
    parts=arg.replace("\\","/").split("/")
    for folder in ("runs","eval"):
        if folder in parts:
            return "/".join(parts[parts.index(folder):])
    return arg


def archive_argv(path):
    return [archive_path(arg) for arg in json.loads(path.read_text(encoding="utf8"))]


def reassembly_command(path):
    """Use package-relative inputs and an empty temporary output for independent verification."""
    argv=archive_argv(path)
    output=4 if path.name=="interruption-command.json" else argv.index("--out")+1
    argv[output]="__FRESH_DIRECTORY__"
    return 'verify=$(mktemp -d) && python '+shlex.join(argv).replace("__FRESH_DIRECTORY__",'"$verify/engine"')


def change_key(run_id):
    if run_id.startswith("B-backlog-cut25-"):
        return "S1+S3"
    if run_id.startswith("heldout-"):
        return run_id.split("-")[2]
    return run_id.split("-")[0]


def gap_counts(rows):
    """Compare the two per-request P95s. SSE blocks need not map one-to-one to tokens."""
    complete=[r for r in rows if r.get("status")=="success" and
              r.get("usage_output_count_matches",True) and
              r.get("client_chunk_p95_us") is not None and r.get("server_itl_p95_us") is not None]
    quadrants={(a,b):[] for a in (True,False) for b in (True,False)}
    for r in complete:
        quadrants[r["client_chunk_p95_us"]>100000,r["server_itl_p95_us"]>100000].append(r)
    visible_only=quadrants[True,False]
    return dict(n_both_p95=len(complete),both_within_100ms=len(quadrants[False,False]),
                visible_only_over_100ms=len(visible_only),engine_only_over_100ms=len(quadrants[False,True]),
                both_over_100ms=len(quadrants[True,True]),
                max_engine_p95_us_when_only_visible_over=max((r["server_itl_p95_us"] for r in visible_only),default=None),
                example_visible_only_request=next((r["request_id"] for r in visible_only),None))


def progressing_90(progress):
    """Largest integer K with progressing decode streams >= K for >=90% of the estimated window."""
    if not progress:
        return None
    histogram=progress["duration_us_by_progressing_count"]
    span=progress["window_us"]
    if span<=0 or sum(histogram.values())!=span:
        raise ValueError("inconsistent progressing-stream histogram")
    elapsed=0
    for count,duration in sorted(histogram.items(),key=lambda x:int(x[0]),reverse=True):
        elapsed+=duration
        if elapsed*10>=span*9:
            return int(count)


def gateway_row(path,measured,branch=None):
    data=json.loads(path.read_bytes())
    if branch:
        data=data[branch]["delivery"]
    groups=("both_within_100ms","wsl_only_over_100ms","gateway_only_over_100ms","both_over_100ms")
    if (data["client_run_id"]!=measured["run_id"] or data["manifest_sha256"]!=measured["manifest_sha256"]
            or data["planned"]!=measured["planned"] or sum(data[k] for k in groups)!=data["paired"]
            or data["paired"]+sum(data["excluded"].values())!=data["planned"]
            or sum(data["individual_gaps"].values())!=data["matched_gap_count"]):
        raise ValueError(f"gateway delivery accounting mismatch: {path}")
    identity=("run_id","phase","round","variant","profile","selected","offered_rps","send_valid","matched_engine")
    return {**{k:measured.get(k) for k in identity},**{k:data[k] for k in ("planned","paired",*groups,
             "gateway_p95_of_p95_us","wsl_p95_of_p95_us","matched_gap_count")},
            **{"gaps_"+k:data["individual_gaps"][k] for k in groups},
            "excluded":json.dumps(data["excluded"],sort_keys=True),"source":path.relative_to(ROOT).as_posix()}


def relative_rows(overall,evidence_row):
    scores={r["run_id"]:r for r in overall}
    plans={}
    for path in sorted(RUNS.glob("*-relative-01/summary.csv")):
        folder=path.parent
        job=json.loads((folder/"job.json").read_bytes())
        anchor=ROOT/job["calibration"]
        for file,sha in ((anchor,job["calibration_sha256"]),
                         (ROOT/job["calibration_score"],job["calibration_score_sha256"]),
                         (RUNS/"development-contract.json",job["development_contract_sha256"])):
            if hashlib.sha256(file.read_bytes()).hexdigest()!=sha:
                raise ValueError(f"relative calibration changed: {file}")
        if Decimal(json.loads(anchor.read_bytes())["highest_observed_pass"])!=Decimal(job["lambda0"]):
            raise ValueError(f"calibration rate changed: {anchor}")
        finished=(folder/"drained.json").is_file()
        with path.open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        available=set()
        for row in rows:
            r=scores[row["run_id"]]
            factor=Decimal(row["factor"])
            key=(job["calibration_sha256"],factor)
            if (row["tag"]!=job["tag"] or Decimal(row["lambda0"])!=Decimal(job["lambda0"]) or
                    row["factor"] not in job["factors"] or
                    Decimal(row["offered_rps"])!=factor*Decimal(job["lambda0"]) or
                    plans.setdefault(key,row["manifest_sha256"])!=row["manifest_sha256"] or
                    any(str(r[field])!=row[field] for field in ("manifest_sha256","planned","success","passes",
                        "send_valid","matched_engine","drain_confirmed","source"))):
                raise ValueError(f"mismatched calibrated rate entry: {path}/{row['run_id']}")
            if row["status"]!="invalid":
                if factor in available:
                    raise ValueError(f"duplicated eligible rate: {path}/{factor}")
                available.add(factor)
            yield dict(**row,phase_drained=finished,calibration_sha256=job["calibration_sha256"],
                       **{k:r.get(k) for k in ("mean_progressing","peak_progressing","progressing_k90_estimate",
                                               "coverage_k64","coverage_k128","coverage_k256")})
        if finished and available!={Decimal(v) for v in job["factors"]}:
            raise ValueError(f"missing calibrated rate after handoff: {folder}")
        evidence_row(folder.name,"相对 A1 开发校准点的五档同清单扫描，含复用窗口",path.relative_to(ROOT).as_posix(),
                     "python report/refresh.py")


def main():
    overall=[]
    evidence=[]
    quality=[]
    capacity=[]
    gaps=[]
    deliveries=[]
    by_change={}
    qa_by_change={}
    invalid={}
    verified={}
    contracts=read_contracts(RUNS)
    attempts,expected=frozen_index.load_journals(RUNS,contracts,formal_fields)
    def evidence_row(ident, scope, raw, command):
        evidence.append(dict(run_id=ident,scope=scope,local_path=raw,recompute=command))
    def priority(path):
        name=path.parent.name.lower()
        diagnostic="audit" in name or name.startswith("analysis-")
        obj=json.loads(path.read_text(encoding="utf8"))
        return diagnostic, not bool(obj.get("matched_engine") or obj.get("tokens_matched")),str(path)
    def include_score(p):
        rid=p.relative_to(RUNS).parts[0]
        if FORMAL.fullmatch(rid) or HELDOUT.fullmatch(rid) or RECHECK.fullmatch(rid):
            return p==RUNS/rid/"assembled/score.json" and p.is_file() and p.stat().st_size
        return p.is_file() and p.stat().st_size
    scores=sorted((p for p in RUNS.rglob("score.json") if include_score(p)), key=priority)
    seen={}
    for path in scores:
        obj=json.loads(path.read_text(encoding="utf8"))
        if "workload" not in obj or obj["workload"]=="mock":
            continue
        rid=path.relative_to(RUNS).parts[0]
        formal=formal_fields(obj.get("client_run_id",rid),obj.get("manifest_sha256"),contracts)
        if formal:
            if obj.get("client_run_id")!=rid:
                raise ValueError(f"formal replay directory differs from its score identity: {rid}")
            formal.update(frozen_index.classify(obj,attempts.get(rid)))
            if formal["phase"]=="transport_check":
                formal.update(selected=False,selection_state="diagnostic_only")
        if obj["workload"]=="diagnostic":
            evidence_row(rid,"带监测的运行时诊断",path.relative_to(ROOT).as_posix(),"与同次服务的 PP 阶段及形状记录核对")
            continue
        details=next((path.parent/n for n in ("request-scores.jsonl","per-request.jsonl") if (path.parent/n).exists()),None)
        if details:
            requests=[json.loads(l) for l in details.read_text(encoding="utf8").splitlines()]
            identity=sorted((r["request_id"],r["planned_us"]) for r in requests)
            signature=(hashlib.sha256(json.dumps(identity).encode()).hexdigest(),obj["window_duration_s"],
                       obj.get("client_run_id",rid) if formal else None)
            if signature in seen:
                evidence_row(rid,f"同一轮独立复算 / {seen[signature]}",path.relative_to(ROOT).as_posix(),
                             "核对对应逐请求 planned_us 和 request_id")
                continue
            seen[signature]=rid
            if obj.get("matched_engine") and any(r.get("server_itl_p95_us") is not None for r in requests):
                gaps.append(dict(run_id=obj.get("client_run_id",rid),workload=obj["workload"],
                                 planned=obj["planned"],success=obj["success"],send_valid=obj["send_valid"],
                                 **gap_counts(requests),source=details.relative_to(ROOT).as_posix()))
        if (path.parent/"client.jsonl").exists():
            meta=json.loads((path.parent/"client-meta.json").read_text(encoding="utf8"))
            inputs=shlex.quote(archive_path(meta["command"][1]))
            directory=path.parent.relative_to(ROOT).as_posix()
            command=f"python eval/score.py {inputs} {directory} --start-s {obj.get('window_start_s',0)} --duration-s {obj['window_duration_s']} --lag-limit-ms {obj['lag_limit_ms']}"
        else:
            exact=next((p for n in ("assemble-command.json","join-command.json","interruption-command.json") if (p:=path.parent/n).is_file()),None)
            command=(reassembly_command(exact)
                     if exact else "eval/assemble.py with this replay's manifest, clock files and recovered engine/routing logs")
        progress=obj.get("progress",{})
        extra=dict(peak_progressing=progress.get("peak_progressing"),mean_progressing=progress.get("mean_progressing"),
                   progressing_k90_estimate=progressing_90(progress),
                   queue_stable=obj.get("queue",{}).get("stable"))
        measured=obj.get("observed_samples",{})
        for metric in ("ttft_us","client_chunk_p95_us","server_itl_p95_us","server_tpot_us"):
            extra["n_"+metric]=measured.get(metric,sum(r.get(metric) is not None for r in requests) if details else None)
        uncertainty=path.parent/"window-bounds.json"
        b=json.loads(uncertainty.read_text(encoding="utf8")) if uncertainty.exists() else obj
        span_bounds=b.get("server_window_duration_bounds_s",[None,None])
        rate_bounds=b.get("output_rate_bounds_tps",[None,None])
        extra.update(engine_window_lower_s=span_bounds[0],engine_window_upper_s=span_bounds[1],
                     output_rate_lower_tps=rate_bounds[0],output_rate_upper_tps=rate_bounds[1],
                     transport_failures=obj.get("failure_reasons",{}).get("transport_or_incomplete"))
        for k,value in progress.get("fraction_at_or_above",{}).items():
            extra["coverage_k"+k]=value
        for k,value in obj.get("guaranteed_coverage_lower_bound",{}).items():
            extra["coverage_lower_k"+k]=value
        extra["certified_queue_stable"]=obj.get("queue_edge_bounds",{}).get("certified_stable")
        overall.append(dict(run_id=obj.get("client_run_id",rid),source=str(path.relative_to(ROOT).as_posix()),**extra,**obj,**formal))
        rate_match=re.search(r"-decode-r(\d+(?:p\d+)?)$",rid)
        schedule=RUNS/rid/"schedule.json"
        injection=re.fullmatch(r"(.+)-inject-(short|long)-(\d+)",rid)
        if injection:
            protocol=json.loads(schedule.read_text(encoding="utf8"))
            if (protocol["intervention"]!=injection[2] or protocol["sha256"]!=obj["manifest_sha256"]
                    or protocol["background"]+protocol["injected"]!=obj["planned"]):
                raise ValueError(f"unexpected intervention schedule: {rid}")
            overall[-1].update(profile="injection-"+injection[2],offered_rps=protocol["offered_rate"])
        elif rid=="A1-reference-raw-k256-pressure-02":
            protocol=json.loads(schedule.read_bytes())
            if protocol["sha256"]!=obj["manifest_sha256"]:
                raise ValueError(f"changed diagnostic pressure profile: {rid}")
            overall[-1].update(profile="pressure-reconnect",offered_rps=protocol["offered_rate"])
        elif formal.get("offered_rps") is not None or rate_match or schedule.exists():
            rate=(formal["offered_rps"] if formal else float(rate_match[1].replace("p",".")) if rate_match
                  else json.loads(schedule.read_text(encoding="utf8"))["offered_rate"])
            overall[-1]["offered_rps"]=rate
            qstate=obj.get("queue",{}).get("stable")
            conservative_queue=obj.get("queue_edge_bounds",{}).get("certified_stable")
            minimum=600 if formal.get("phase") in ("primary","challenge") else 180
            long_enough=((not formal or formal["selected"]) and obj["send_valid"] and obj.get("matched_engine") and
                         obj.get("drain_confirmed") and obj["planned"]>=24 and (span_bounds[0] or 0)>=minimum)
            supported=None
            if long_enough:
                if obj["pass_ratio"]<.95 or obj.get("queue_edge_bounds",{}).get("certified_unstable"):
                    supported=False
                elif conservative_queue is True:
                    supported=True
            capacity.append(dict(run_id=obj.get("client_run_id",rid),offered_rps=rate,window_duration_s=obj["window_duration_s"],planned=obj["planned"],
                passes=obj["passes"],send_valid=obj["send_valid"],pass_ratio=obj["pass_ratio"],
                output_tokens_s=obj.get("output_tokens_s"),goodput_rps=obj["goodput_rps"],
                queue_stable=obj.get("queue",{}).get("stable"),matched_engine=obj.get("matched_engine"),
                certified_queue_stable=conservative_queue,engine_window_lower_s=span_bounds[0],
                drain_confirmed=obj.get("drain_confirmed"),engine_window_upper_s=span_bounds[1],
                extended_evidence=supported is not None,sustainable_rps_supported=supported,
                source=path.relative_to(ROOT).as_posix(),**{k:v for k,v in formal.items() if k!="offered_rps"}))
        key=formal.get("variant",change_key(rid))
        ident=obj.get("client_run_id",rid)
        by_change.setdefault(key,[]).append(ident)
        if obj["send_valid"] and obj.get("matched_engine"):
            verified.setdefault(key,[]).append(ident)
        if not obj["send_valid"] or obj.get("matched_engine") is False:
            invalid.setdefault(key,[]).append(ident)
        evidence_row(rid,obj["workload"],str(path.parent.relative_to(ROOT).as_posix()),command)
        delivery=path.parent/"gateway-delivery.json"
        branch=None
        if injection and not delivery.exists() and (path.parent/"assemble-command.json").exists():
            delivery=RUNS/f"{injection[1]}-injection-audit-{injection[3]}"/"comparison.json"
            branch=injection[2]
        if delivery.is_file() and delivery.stat().st_size:
            deliveries.append(gateway_row(delivery,overall[-1],branch))
            cmd=next(p for name in ("assemble-command.json","join-command.json") if (p:=path.parent/name).is_file())
            argv=archive_argv(cmd)
            evidence_row(ident,"相同 SSE 字节边界的网关与 WSL 间隔配对",delivery.relative_to(ROOT).as_posix(),
                         shlex.join(["python","eval/gateway_delivery.py",argv[2],path.parent.relative_to(ROOT).as_posix(),
                                     argv[argv.index("--gateway-log")+1]]))
    if deliveries:
        table("gateway-delivery.csv",list(deliveries[0]),deliveries)
    relative=list(relative_rows(overall,evidence_row))
    if relative:
        table("relative-capacity.csv",list(relative[0]),relative)
    for p in sorted(RUNS.glob("*/*/gateway-errors.json")):
        audit=json.loads(p.read_bytes())
        evidence_row(audit["run_id"],"WSL HTTP 失败逐项关联到上游异常、路由负载和引擎终态",
                     p.relative_to(ROOT).as_posix(),shlex.join(
                         ["python","eval/gateway_errors.py","runs/"+audit["run_id"],audit["gateway"]]))
    for p in sorted(RUNS.glob("*-pressure-*/engine/reconnect-audit.json")):
        evidence_row(p.parent.parent.name,"同一压力清单的原始中断与独立重连逐请求审计",
                     p.relative_to(ROOT).as_posix(),shlex.join(
                         ["python","eval/recheck_pair.py",p.parent.parent.relative_to(ROOT).as_posix()]))
    for p in sorted(RUNS.glob("*-pressure-*/engine/interruption-audit.json")):
        evidence_row(p.parent.parent.name,"逐 ID 核对发压中断、缺失和引擎终止",
                     p.relative_to(ROOT).as_posix(),shlex.join(
                         ["python","eval/recheck_pair.py",p.parent.parent.relative_to(ROOT).as_posix(),"--original"]))
    for p in sorted(RUNS.glob("G16-solo-nofile-*/nofile-*.jsonl")):
        evidence_row(p.parent.name,"在 A2 压力窗与 A1 交接之间记录网关文件描述符上限变动",
                     p.relative_to(ROOT).as_posix(),"核对两行的 PID、进程开始时间、软硬上限与已打开的文件描述符数")
    for path in sorted(RUNS.rglob("quality.json")):
        if not path.stat().st_size:
            continue
        scored = path.parent/"quality-paired.json"
        use_retry = scored.exists() and (path.parent/"nll-retry1.jsonl").exists()
        chosen=scored if scored.exists() and scored.stat().st_size else path
        obj=json.loads(chosen.read_text(encoding="utf8"))
        rid=path.relative_to(RUNS).parts[0]
        if "questions" not in obj:
            continue
        meta=json.loads((path.parent/"client-meta.json").read_text(encoding="utf8"))
        plan=archive_path(meta["command"][1])
        scope=path.parent.relative_to(RUNS).as_posix()
        split=path.parent.name if path.parent.name in ("development","validation","holdout") else (
            "validation" if "validation-input" in plan else "development")
        qa_by_change.setdefault(change_key(rid),[]).append(scope)
        detailed=path.parent/("quality-paired-rows.jsonl" if (path.parent/"quality-paired-rows.jsonl").exists() else "quality-rows.jsonl")
        qrows=[json.loads(l) for l in detailed.read_text(encoding="utf8").splitlines()] if detailed.exists() else []
        inputs=ROOT/plan
        input_rows=[json.loads(l) for l in inputs.read_text(encoding="utf8").splitlines()] if inputs.exists() else []
        retained=[r["used_context_tokens"]/r["source_context_tokens"] for r in input_rows if r.get("source_context_tokens")]
        if not retained:
            retained=[r["context_kept_tokens"]/r["context_original_tokens"] for r in qrows if r.get("context_original_tokens")]
        qualified=dict(questions_with_generation=sum(r["status"]=="success" for r in qrows),
                       questions_with_generation_and_nll=sum(r["status"]=="success" and r.get("n_ref",0)>0 for r in qrows),
                       contexts_cropped=sum(v<1 for v in retained) if retained else None)
        if obj.get("paired_complete") is True and "complete_paired_questions" not in obj:
            # Earlier scoring recorded the all-complete flag without the count.
            if qualified["questions_with_generation_and_nll"]!=obj["questions"]:
                raise ValueError(f"paired completion disagrees with individual responses: {scope}")
            qualified["complete_paired_questions"]=obj["questions"]
        quality.append(dict(run_id=scope,split=split,manifest=plan,sha256=meta["manifest_sha256"],
                            scoring_source=chosen.relative_to(ROOT).as_posix(),**(qualified|obj)))
        nll_file="nll-retry1.jsonl" if use_retry else "nll.jsonl"
        client_file="client.jsonl"
        if (path.parent/"client-quality-merged.jsonl").exists():
            client_file="client-quality-merged.jsonl"
            nll_file="nll-quality-merged.jsonl"
        base_arg=""
        identity=path.parent.parent/"quality-run.json"
        if obj.get("baseline_rows"):
            base_arg=" --base "+shlex.quote(archive_path(obj["baseline_rows"]))
        elif identity.exists() and (base:=json.loads(identity.read_text(encoding="utf8")).get("base")):
            base_arg=" --base "+shlex.quote((Path(archive_path(base))/split/"quality-rows.jsonl").as_posix())
        elif chosen.name=="quality-paired.json" and rid in ("A1-eager-WSL-01-quality-short","A1-graph-raw-01-quality-short","A2-graph-raw-01-quality-short"):
            base_arg=" --base runs/A0-WSL-01-quality-short/quality-rows.jsonl"
        evidence_row(scope,split+" QA",str(path.parent.relative_to(ROOT).as_posix()),
                     f"python eval/quality.py {shlex.quote(plan)} runs/{scope}/{client_file} --nll runs/{scope}/{nll_file} --rows /tmp/{rid}-{split}-rows.jsonl{base_arg}")
    evidence_row("historical-replay","交接 collective 与双卡合成 BF16 边界","runs/historical-replay","python analysis/replay_history.py --help")
    evidence_row("WSL-score-verification","按原始请求和各轮独立事件核对总表","report/overall.csv",
                 "python eval/verify_archive.py --out /tmp/moe-score-verification.csv")
    evidence_row("WSL-quality-verification","按原始回答与逐 token 参考分数核对逐题、文档和配对结果","report/quality.csv",
                 "python eval/verify_quality.py --out /tmp/moe-quality-verification.csv")
    for script, artifact, scope in [
            ("quality_review","quality-review.json","首次与独立复测的覆盖率、逐文档配对和区间"),
            ("holdout_cases","holdout-by-question.csv","55 道留出题的输出截断与得失分，独立 BF16 复测单列"),
            ("optimization_effects","optimization-effects.csv","同一批请求配对，分别核对时延和窗内产出"),
            ("duration_pairs","service-interval-requests.csv","WSL 与选组到末 token 的逐请求用时差"),
            ("duration_pairs","mixed-by-length.csv","相同 Azure 到达和长度轨迹下的输入分组"),
            ("paired_tail","round2-requests.csv","第二轮逐条计时与发送至选组、末 token 至接收的校时界"),
            ("paired_tail","round2-summary.json","第二轮长窗分位数、集中入场和尾部请求的分段统计"),
            ("concurrency_budget","concurrency-budget.csv","真实出字持续时间与请求总量上界"),
            ("realized_load","realized-load.csv","计划、选组、服务端完成与 WSL 收全"),
            ("engine_pairs","引擎配对.md","服务端均完整提交的共同编号")]:
        if (HERE/artifact).is_file():
            evidence_row("offline-"+Path(artifact).stem,scope,"report/"+artifact,
                         "python -B analysis/"+script+".py")
    for folder, run_id in [("walkthrough-ep7","formal-8f42bf7a-r2-A2-t2"),
                           ("walkthrough-final","formal-8f42bf7a-r2-B-t1")]:
        if (HERE/folder/"walkthrough.json").is_file():
            evidence_row(run_id,"第二轮跨窗产出与实际进展路数手算",
                         "report/"+folder+"/walkthrough.json",
                         f"python -B eval/window_walkthrough.py runs/{run_id}/assembled --out report/{folder}")
    if (HERE/"development-pairs.csv").is_file():
        evidence_row("development-pairs","同清单按请求 ID 分别复算 WSL 及服务端的新增和失去达标",
                     "report/development-pairs.csv","python -B analysis/development_pairs.py --out /tmp/moe-development-pairs.csv")
    for prefix in ("paired","challenge"):
        for p in sorted(RUNS.glob(prefix+"-*/component-pairs.csv")):
            evidence_row(p.parent.name,"入选轮次内各个直接父组和候选的请求净增及路由分布",
                         p.relative_to(ROOT).as_posix(),"python -B analysis/paired_results.py "+shlex.quote(p.parent.relative_to(ROOT).as_posix()))
    evidence_row("WSL-connection-impact","逐轮按输入长度和客户端连接状态拆分首字与块间隔","report/connection-impact.csv",
                 "python analysis/link_impact.py")
    evidence_row("WSL-mock-32rps-v1","环回客户端精度与失分规则","runs/WSL-mock-32rps-v1","python client/check_mock.py --seed runs/client-input-v1/smoke.jsonl --out /tmp/verify-mock")
    evidence_row("WSL-mock-raw-32rps-v1","RAW 时钟环回发压","runs/WSL-mock-raw-32rps-v1","python client/check_mock.py --seed runs/client-input-v1/smoke.jsonl --out /tmp/verify-raw")
    if (RUNS/"G9-native-repeat-nll-01/audit.json").is_file():
        evidence_row("G9-native-repeat-nll-01","同一原生 PP2 PID 两遍串行 NLL","runs/G9-native-repeat-nll-01/audit.json",
                     "python eval/nll_repeat.py runs/client-input-v1/dev-qa-aux.jsonl runs/S1-static-raw-01-quality-aux runs/G9-native-repeat-nll-01 runs/G9-fixed-C/routes.jsonl runs/S1-pp2-native-clean-01")
    if (RUNS/".arbor/replay-card-minutes.csv").is_file():
        evidence_row("replay-card-minutes","实际分配卡分钟与整机机会成本","runs/.arbor/replay-card-minutes.csv",
                     "python analysis/replay_cost.py runs --out /tmp/moe-replay-card-minutes.csv")
    for p in sorted(RUNS.glob("wire-*-vs-*/summary.json")):
        child,parent=p.parent.name.removeprefix("wire-").split("-vs-",1)
        evidence_row(p.parent.name,"固定路由逐请求性能、质量与 token 序列配对",p.relative_to(ROOT).as_posix(),
                     shlex.join(["python","eval/wire_pair.py",parent,child]))
    for p in sorted(RUNS.glob("wire-*-vs-*/*-capacity/summary.json")):
        record=json.loads(p.read_text(encoding="utf8"))
        parent=RUNS/record["parent"]["client_run_id"]/"engine"
        candidate=RUNS/record["candidate"]["client_run_id"]/"engine"
        manifest=json.loads((parent/"assemble-command.json").read_text(encoding="utf8"))[1]
        evidence_row(f"{p.parent.parent.name}/{p.parent.name}","相同压力与路由下的主组、辅助组达标数和延迟",
                     p.relative_to(ROOT).as_posix(),shlex.join(["python","eval/window_pair.py",manifest,
                     parent.relative_to(ROOT).as_posix(),candidate.relative_to(ROOT).as_posix(),p.parent.relative_to(ROOT).as_posix()]))
    for p in sorted(RUNS.glob("*-fixed-reconnect-01-mixed/reconnect.json")):
        rid=p.parent.name
        source=json.loads(p.read_text(encoding="utf8"))
        evidence_row(rid,"原 SSH 断链后的单次同配置混合诊断",p.relative_to(ROOT).as_posix(),
                     f"核对 {source['original']}/engine/transport-audit.json、同目录 wsl-tunnel-journal.txt 和 engine/score.json")
    for p in sorted(RUNS.glob("*/engine/causal-ttft.jsonl")):
        engine=p.parent
        cmd=json.loads((engine/"assemble-command.json").read_text(encoding="utf8"))
        gateway=cmd[cmd.index("--gateway-log")+1]
        evidence_row(engine.parent.name,"按实际消息先后计算跨主机首字上下界",p.relative_to(ROOT).as_posix(),
                     shlex.join(["python","eval/ttft_parts.py",cmd[2],engine.relative_to(ROOT).as_posix(),"--gateway",gateway]))
    for p in sorted(RUNS.glob("*/engine/causal-window.json")):
        engine=p.parent
        audit=json.loads(p.read_text(encoding="utf8"))
        evidence_row(engine.parent.name,"用请求及探针收紧服务端时钟界的离线复核",p.relative_to(ROOT).as_posix(),
                     shlex.join(["python","eval/ttft_parts.py",(engine.parent/"replay").relative_to(ROOT).as_posix(),
                                 engine.relative_to(ROOT).as_posix(),"--gateway",audit["gateway_log"],"--window"]))
    for p in sorted(RUNS.glob("*/engine/full-engine-progress.json")):
        engine=p.parent
        evidence_row(engine.parent.name,"含预热与排空的全程实际 decode 进展",p.relative_to(ROOT).as_posix(),
                     shlex.join(["python","eval/full_progress.py",engine.relative_to(ROOT).as_posix()]))
    for name in ("CUDA-sm89-link-0001","CUDA-sm89-bitmap-idle-0001","A1-convert-02","Q1-mse-layer-01"):
        folder=RUNS/name
        if folder.exists():
            command=next((p.relative_to(ROOT).as_posix() for p in (folder/"command.txt",folder/"command.sh",folder/"convert.log") if p.exists()),"检查同目录归档")
            evidence_row(name,"CUDA 数值、链路或权重转换直接实验",folder.relative_to(ROOT).as_posix(),command)
    bursts=[]
    for p in sorted(set(RUNS.glob("*/engine/burst-recovery.json"))|set(RUNS.glob("heldout-*/assembled/burst-recovery.json"))):
        engine=p.parent
        run=engine.parent
        src=next(engine/n for n in ("assemble-command.json","join-command.json") if (engine/n).exists())
        argv=json.loads(src.read_text(encoding="utf8"))
        gateway=argv[argv.index("--gateway-log")+1]
        client=run/"measure/replay" if engine.name=="assembled" else run
        evidence_row(run.name,"突发对原有流的停顿、排空与回落",p.relative_to(ROOT).as_posix(),
                     shlex.join(["python","eval/burst.py",argv[1],client.relative_to(ROOT).as_posix(),
                                 engine.relative_to(ROOT).as_posix(),"--gateway",gateway]))
        b=json.loads(p.read_text(encoding="utf8"))
        gateway_stats=b.get("gateway") or b
        scored=json.loads((engine/"score.json").read_bytes())
        selection=frozen_index.classify(scored,attempts.get(run.name)) if engine.name=="assembled" else {}
        burst_counts=dict(planned=scored["planned"],routed=scored.get("route_count"),token_records=scored.get("tokens_matched"))
        b={**burst_counts,**b}
        bursts.append(dict(run_id=run.name,scope="holdout" if engine.name=="assembled" else "development",
                           **selection,source=p.relative_to(ROOT).as_posix(),**{k:b.get(k) for k in ("planned","routed","token_records",
                           "active_at_first_long","stalled_more_than_100ms","p95_time_to_next_engine_token_us")},
                           **{k:gateway_stats.get(k) for k in ("gateway_peak_outstanding","last_route_to_last_gateway_end_s",
                           "quiet_onset_after_last_route_s","quiet_confirmed_after_last_route_s","quiet_status")}))
    for p in sorted(RUNS.rglob("crossing-sse-example.json")):
        engine=p.parent
        argv=json.loads((engine/"assemble-command.json").read_text(encoding="utf8"))
        evidence_row(p.relative_to(RUNS).parts[0],"跨窗请求与单块包含多个 token 的实录",p.relative_to(ROOT).as_posix(),
                     shlex.join(["python","eval/request_example.py",argv[1],argv[2],engine.relative_to(ROOT).as_posix()]))
    for p in sorted(RUNS.glob("S1-guard-*/engine/guard-summary.json")):
        engine=p.parent.relative_to(ROOT).as_posix()
        evidence_row(p.parent.parent.name,"逐请求入场状态与两种分流对照",p.relative_to(ROOT).as_posix(),
                     shlex.join(["python","eval/policy_effect.py",engine,engine.replace("S1-guard-","S1-backlog-"),
                                 engine.replace("S1-guard-","S1-deadline-")]))
    direct={}
    for p in sorted(RUNS.glob("WSL-tunnel-cadence-pair-*/evidence.md")):
        evidence_row(p.parent.name,"隧道与本机可见块间隔的独立校准",p.relative_to(ROOT).as_posix(),
                     shlex.join(["python","ops/cadence_pair.py","--recompute",p.parent.relative_to(ROOT).as_posix()]))
    for p in sorted(RUNS.glob("*-injection-audit-*/evidence.md")):
        match=re.fullmatch(r"(.+)-injection-audit-(\d{2,})",p.parent.name)
        if not match or int(match[2])<1:
            continue
        name,attempt=match[1],int(match[2])
        command=["python","analysis/injection.py",name]
        if attempt>1:
            command.extend(["--attempt",str(attempt)])
        evidence_row(p.parent.name,"400 条背景流后追加 8 条短输入或长输入的干扰对照",
                     p.relative_to(ROOT).as_posix(),shlex.join(command))
        key=change_key(name)
        direct[key]=" + ".join(x for x in (direct.get(key),p.relative_to(ROOT).as_posix()) if x)
    if (RUNS/"A1-convert-02/conversion.json").exists():
        direct["A1"]="runs/A1-convert-02/conversion.json"
    if (RUNS/"HW0-intake/instance.txt").exists():
        direct["HW0"]=" + ".join("runs/"+p for p in (
            "HW0-intake/instance.txt", "historical-replay/collective.csv", "G1-A0/physical-gpus.jsonl",
            "A1-graph-kernel-timeline/common-interval.csv", "A2-graph-kernel-timeline/common-interval.csv"
            ) if (RUNS/p).is_file())
    for key,name in [("A0","A0-ep8-01"),("A1","A1-ep8-graph-01"),("A2","A2-ep7-graph-01"),
                     ("A0","A0-ep8-graph-01"),("A1","A1-ep8-clean-02"),("A2","A2-ep7-clean-02"),
                     ("A3","A3-ep6-graph-01"),("A4","A4-ep2-graph-01"),("A5","A5-pp2-graph-01")]:
        folder=RUNS/name
        if (folder/"serve.log").exists() and (folder/"gpus.csv").exists():
            logs=f"runs/{name}/serve.log + runs/{name}/gpus.csv"
            if list(folder.glob("expert-map-*.jsonl")):
                logs+=f" + runs/{name}/expert-map-*.jsonl"
            if list(folder.glob("pp-layers-*.jsonl")):
                logs+=f" + runs/{name}/pp-layers-*.jsonl"
            direct[key]=" + ".join(part for part in (direct.get(key),logs) if part)
    kv=[]
    for p in sorted(RUNS.rglob("kv-baseline.json")):
        source=p.parent/"score.json"
        if not p.stat().st_size or not source.is_file():
            continue
        score=json.loads(source.read_text(encoding="utf8"))
        s=json.loads(p.read_text(encoding="utf8"))
        run_id=score.get("client_run_id",p.relative_to(RUNS).parts[0])
        for rank in s.get("ranks",[]):
            kv.append(dict(run_id=run_id,workload=score.get("workload"),send_valid=score.get("send_valid"),
                matched_engine=score.get("matched_engine"),server_start_us=s.get("server_start_us"),
                server_stop_us=s.get("server_stop_us"),**rank,source=p.relative_to(ROOT).as_posix()))
        evidence_row(run_id,"对应测量窗内的 KV 占用、抢占和调度逻辑行",p.relative_to(ROOT).as_posix(),
                     shlex.join(["python","eval/kv_baseline.py",p.parent.relative_to(ROOT).as_posix()]))
    if kv:
        table("kv-observations.csv",list(kv[0]),kv)
        direct["K0"]="report/kv-observations.csv"
        if (RUNS/"K0-attention-context-01/comparison.json").exists():
            direct["K0"]+=" + runs/K0-attention-context-01/comparison.json"
    pressure=[]
    for p in sorted(RUNS.glob("*/engine/full-kv-pressure.json")):
        if not p.stat().st_size:
            continue
        s=json.loads(p.read_text(encoding="utf8"))
        score=json.loads((p.parent/"score.json").read_text(encoding="utf8"))
        cfg=s["launch_settings"]
        progress=s.get("progress_over_warmup_and_drain",{})
        source=p.relative_to(ROOT).as_posix()
        evidence_row(p.parent.parent.name,"整批长输入的缓存压力与排空",source,
                     shlex.join(["python","eval/kv_pressure.py",s["plan"],p.parent.relative_to(ROOT).as_posix(),s["service"]]))
        pressure.append(dict(run_id=p.parent.parent.name,scope=score.get("workload"),service=s["service"],plan=s["plan"],
            attention=cfg.get("--attention-backend"),kv_dtype=cfg.get("--kv-cache-dtype"),
            fixed_kv_bytes_per_device=cfg.get("--kv-cache-memory-bytes"),capacity_tokens=s.get("unified_cache_capacities_tokens"),
            **{k:s.get(k) for k in ("planned","routed","complete","passes","send_valid","planned_prefill_tokens",
                "scheduled_prefill_rows","recorded_preemptions","peak_running","peak_waiting","kv_peak_fraction",
                "observed_output_tokens","p95_ttft_us","p95_of_request_chunk_p95_us")},
            p95_of_request_itl_p95_us=score.get("p95_of_request_itl_p95_us"),matched_engine=score.get("matched_engine"),
            missing_terminal_records=len(s["admitted_without_engine"]),peak_progressing=progress.get("peak_progressing"),
            active_span_us=progress.get("window_us"),source=source))
    if pressure:
        table("kv-pressure.csv",list(pressure[0]),pressure)
    for p in sorted(RUNS.glob("K1-*-reconnect-*-kv-long*/reconnect.json")):
        attempt=p.parent.name.split("-reconnect-")[1].split("-")[0]
        evidence_row(p.parent.name,"独立断线复核，原计划成绩保留",p.relative_to(ROOT).as_posix(),
                     "bash eval/kv_reconnect.sh "+attempt)
    audit=RUNS/"K1-triton-queue-01/long32-window-audit.json"
    if audit.is_file():
        direct["K1"]=audit.relative_to(ROOT).as_posix()
        evidence_row(audit.parent.name,"按请求 ID 和时间窗复核 FP8 长输入三次回放的终结事件",
                     direct["K1"],"python eval/kv_tunnel_audit.py --out /tmp/kv-window-audit.json")
    reference=RUNS/"A0-reference-pairs-01/summary.csv"
    bf16_pairs=[]
    if reference.is_file():
        with reference.open(encoding="utf-8-sig") as f:
            pairs=list(csv.DictReader(f))
        if pairs:
            bf16_pairs=pairs
            table("bf16-quality-pairs.csv",list(pairs[0]),pairs)
            with (reference.parent/"length-pairs.csv").open(encoding="utf-8-sig") as f:
                strata=list(csv.DictReader(f))
            if {(r["baseline"],r["candidate"]) for r in strata if r["axis"]=="all"} != {
                    (r["baseline"],r["candidate"]) for r in pairs}:
                raise ValueError("BF16 quality pair and length-strata cohorts differ")
            table("bf16-quality-strata.csv",list(strata[0]),strata)
            bases=sorted({"runs/"+row["baseline"] for row in pairs})
            evidence_row(reference.parent.name,"按完全相同的清单配对原始 BF16 参考并按长度分桶",
                         reference.relative_to(ROOT).as_posix(),shlex.join(
                         ["python","eval/bf16_reference.py","/tmp/moe-bf16-pairs",*bases]))
            for key in {"A0",*(change_key(row["candidate"]) for row in pairs)}:
                direct[key]=" + ".join(x for x in (direct.get(key),reference.relative_to(ROOT).as_posix()) if x)
    for name in ("B4","S2-ep6"):
        for stage,suffix in (("compare","compare"),("compare","matched"),("validation","validation-matched")):
            p=RUNS/f"{name}-{suffix}-01"/"summary.csv"
            if not p.is_file():
                continue
            key=change_key(name)
            direct[key]=" + ".join(x for x in (direct.get(key),p.relative_to(ROOT).as_posix()) if x)
            evidence_row(p.parent.name,"按同一清单核对逐请求选组变化、各副本达标数与整机差值",
                         p.relative_to(ROOT).as_posix(),shlex.join(
                         ["python","eval/layout_pair.py",name,stage,"/tmp/"+p.parent.name]))
    for p in sorted(RUNS.glob("*-queue-01/scored.json")):
        obj=json.loads(p.read_text(encoding="utf8"))
        if "job" not in obj:
            continue
        evidence_row(p.parent.name,"逐服务目录核对请求终结与调度 PID",p.relative_to(ROOT).as_posix(),
                     shlex.join(["python","eval/layout_evidence.py",p.parent.relative_to(ROOT).as_posix(),"--wait-s","0"]))
        key=change_key(obj["job"]["tag"])
        direct[key]=" + ".join(x for x in (direct.get(key),p.relative_to(ROOT).as_posix()) if x)
    for mode in ("C0","C1","C2","C3"):
        if (RUNS/"CUDA-local-codec-0001/check.jsonl").exists():
            direct[mode]="runs/CUDA-local-codec-0001/check.jsonl + runs/historical-replay/boundary.csv"
            if (RUNS/"CUDA-sm89-link-0001/replay.json").exists():
                direct[mode]+=" + runs/CUDA-sm89-link-0001/replay.json"
        stage=RUNS/(mode+"-PP-evidence-01")
        if (stage/"execution-proof.json").is_file():
            direct[mode]+=" + "+(stage/"execution-proof.json").relative_to(ROOT).as_posix()+" + "+(stage/"pp-row-summary.json").relative_to(ROOT).as_posix()
    if (RUNS/"Q1-mse-layer-01/paired-layer.json").exists():
        direct["Q1"]=" + ".join(x for x in (direct.get("Q1"),"runs/Q1-mse-layer-01/paired-layer.json") if x)
        if (RUNS/"Q1-mse-full-01/conversion.json").exists():
            direct["Q1"]+=" + runs/Q1-mse-full-01/conversion.json"
    for key,refs in {
        "S1":["S1-A5-calibration/clean-stage-fit-02.audit.json","S1-A5-calibration/paired-stage-03/fit.json",
              "S1-guard-raw-k64-pressure-01/engine/guard-summary.json"],
        "B4":["B4-compare-01/by-replica.csv","B4-compare-01/route-changes.csv",
              "B4-compare-01/quality-paired.json","B4-compare-01/capacity-choice.json"],
        "B":["frozen-01/choice.json","frozen-01/selection.json","frozen-01/contract.json"],
        "S2":["S2-diag-calibration-01/burst.json","S2-diag-calibration-01/costs.json",
              "S2-ep6-compare-01/main-budget-steps.csv","S2-ep6-compare-01/development-choice.json",
              "S2-main-recheck-01/summary.json","S2-main-recheck-01/budget-steps.csv",
              "S2-fixed1024-cost-table-02/fit-audit.json","S2-adaptive-raw-k64-pressure-01/engine/scheduler-audit.json"],
        "S3":["A5-PP2-concurrent12-overlap-03/overlap.json","A5-PP2-concurrent12-overlap-03/cut-projection.csv"],
        "C4":["C4-offline-ranking-01/costs.csv","C4-PP-evidence-01/execution-proof.json",
              "C4-PP-evidence-01/pp-row-summary.json"],
        "K1":[p.relative_to(RUNS).as_posix() for pattern in ("K1-pp2-*/serve.log",
              "K1-triton-*-raw-01-kv-long*/engine/full-kv-pressure.json") for p in sorted(RUNS.glob(pattern))],
        "R0":["R0-prefreeze-01/predictions.csv","R0-prefreeze-01/outcomes-first-scheduled.csv",
              "R0-prefreeze-01/outcomes-reconnect-sensitivity.csv","R0-prefreeze-01/outcome.md"],
        "S1+S3":["B-backlog-cut25-vs-native-backlog/steady/summary.json",
                 "B-backlog-cut25-validation-01-validation-quality/quality-paired.json"],
    }.items():
        existing=["runs/"+ref for ref in refs if (RUNS/ref).is_file()]
        if existing:
            direct[key]=" + ".join(x for x in (direct.get(key),*existing) if x)
    per=[]
    with (ROOT/"02_实验清单.csv").open(encoding="utf-8-sig") as f:
        changes=list(csv.DictReader(f))
        if "Q1" in direct:
            changes.append({"ID":"Q1","实验或改动":"专家 W4 分组尺度 MSE 校准","父对照":"A1"})
        if "S1+S3" in direct:
            changes.append({"ID":"S1+S3","实验或改动":"按积压分流配合 25/23 切层","父对照":"按积压分流的原生 24/24"})
        for item in changes:
            key=item["ID"]
            actual=by_change.get(key,[])
            direct_proof=direct.get(key,"")
            qa=qa_by_change.get(key,[])
            observed=[]
            if direct_proof:
                observed.append("直接证据已归档")
            codec_summary=RUNS/(key+"-PP-evidence-01")/"pp-row-summary.json"
            if codec_summary.is_file():
                stats=json.loads(codec_summary.read_text(encoding="utf8"))
                observed.append(f"诊断 {stats['steps']} 个边界步，{stats['device_packets']} 个设备数据包，"
                                f"实际载荷 {stats['device_payload_bytes']} B，同形状双 BF16 {stats['native_device_payload_bytes']} B")
            if actual:
                observed.append(f"{len(actual)} 轮真实 WSL 回放")
            if key in verified:
                observed.append(f"{len(verified[key])} 轮客户端与引擎匹配、发压有效")
            if qa:
                observed.append(f"{len(qa)} 份 QA 分数")
            mixed=[r for r in overall if r["run_id"] in actual and r["workload"]=="development"
                   and r["run_id"].endswith("-mixed") and r["planned"]==24]
            short=[r for r in capacity if r["run_id"] in actual and r["offered_rps"]==2.5
                   and r["window_duration_s"]==60 and r["planned"]==150]
            extended=[r for r in capacity if r["run_id"] in actual and r["window_duration_s"]>=180]
            def passes(r):
                return f"{r['run_id']} {r['passes']}/{r['planned']}" + ("" if r["send_valid"] else " 发压无效")
            paired=[
                f"{q['run_id']} ΔF1={q['delta_f1_points']:+.3f} ΔNLL={q['delta_nll_nat_per_token']:+.5f} "
                f"({q['documents']}篇，{q['reference_tokens']}参考token)"
                for q in quality if q["run_id"] in qa and q.get("paired_complete")
                and q.get("delta_nll_nat_per_token") is not None]
            bf16=[
                f"{q['candidate']} vs {q['baseline']} ΔF1={float(q['delta_f1']):+.3f} "
                f"ΔNLL={float(q['delta_nll']):+.5f} ({q['complete_pairs']}/{q['questions']}题)"
                for q in bf16_pairs if q["candidate"] in qa and q["complete_pairs"]==q["questions"]
                and q["delta_f1"] and q["delta_nll"]]
            pending=[]
            if key=="K0" and kv:
                observed.append(f"对应 {len(set(r['run_id'] for r in kv))} 个有调度记录的运行，共 {len(kv)} 行逐调度进程观测")
            elif key=="R0" and direct_proof:
                observed.append("实际 mixed 运行用于核对事前预测与重连敏感性")
                pending.append("缺少固定搜索顺序的等 GPU 分钟对照，不能判断预算节省")
            elif key=="HW0" and "common-interval" in direct_proof:
                observed.append("拓扑探针、同卡数换卡与原生 EP8、EP7 单独时间线")
            elif not actual and not direct_proof:
                pending.append("直接证据和本项目整机数据")
            elif not actual:
                pending.append("该变化的单项整机结果")
            elif key not in verified:
                pending.append("可同时复算客户端与引擎的有效轮次")
            per.append(dict(id=key,change=item["实验或改动"],parent=item["父对照"],
                            direct=direct_proof,e2e_run_ids=" ".join(actual),quality_run_ids=" ".join(qa),
                            mixed24=" | ".join(map(passes,mixed)),decode_2p5_short=" | ".join(map(passes,short)),
                            extended_capacity=" | ".join(f"{passes(r)} @ {r['offered_rps']:g} RPS" for r in extended),
                            paired_question_quality=" | ".join(paired),bf16_reference_quality=" | ".join(bf16),
                            observed="，".join(observed),invalid_runs=" ".join(invalid.get(key,[])),pending="、".join(pending)))
    frozen_index.summarize(overall,attempts,expected,table)
    protocol=["phase","profile","round","attempt","variant","layout","configuration","contract_sha256",
              "measurement_valid","selected","selection_state"]
    table("overall.csv",["run_id","manifest_sha256",*protocol,"offered_rps","trace_target_rps","workload","clock","window_duration_s","planned","success","passes",
          "pass_ratio","goodput_rps","short_p95_ttft_us","long_p95_ttft_us","p95_of_request_chunk_p95_us",
          "p95_of_request_itl_p95_us","p95_tpot_us","output_tokens_s","send_late_p99_us","send_valid","matched_engine",
          "drain_confirmed","engine_window_s","engine_window_lower_s","engine_window_upper_s","output_rate_lower_tps","output_rate_upper_tps",
          "route_count","tokens_matched","aborts_recorded","transport_failures","peak_progressing","mean_progressing","progressing_k90_estimate","coverage_k8","coverage_k16","coverage_k32","coverage_k64",
          "coverage_k128","coverage_k256",*[f"coverage_lower_k{k}" for k in (8,16,32,64,128,256)],
          "n_ttft_us","n_client_chunk_p95_us","n_server_itl_p95_us","n_server_tpot_us",
          "queue_stable","certified_queue_stable","accepted_levels","source"],overall)
    table("capacity.csv",["run_id",*protocol,"offered_rps","window_duration_s","planned","passes","send_valid","pass_ratio","output_tokens_s",
          "goodput_rps","queue_stable","certified_queue_stable","engine_window_lower_s","engine_window_upper_s",
          "matched_engine","drain_confirmed","extended_evidence","sustainable_rps_supported","source"],capacity)
    by_layout={}
    for run in capacity:
        if run["planned"]>=24 and run["window_duration_s"]>=180 and (not run.get("phase") or run.get("selected")):
            name=run.get("capacity_group") or re.split(r"-(?:clean-capacity|raw-capacity|capacity)-",run["run_id"],maxsplit=1)[0]
            by_layout.setdefault(name,[]).append(run)
    observed=[]
    for layout,records in sorted(by_layout.items()):
        passes={r["offered_rps"] for r in records if r["sustainable_rps_supported"] is True}
        fails={r["offered_rps"] for r in records if r["sustainable_rps_supported"] is False}
        high=max(passes,default=None)
        next_fail=min((v for v in fails if high is not None and v>high),default=None)
        client_slo_fails={r["offered_rps"] for r in records if r["send_valid"] and r["pass_ratio"]<.95}
        observed.append(dict(layout=layout,highest_observed_passing_rps=high,lowest_observed_failing_rps_above=next_fail,
                             lowest_observed_failing_rps_any=min(fails,default=None),
                             rates_with_observed_client_slo_failure=sorted(client_slo_fails),
                             all_observed_failing_rps=sorted(fails),
                             passing_and_failing_at_same_rps=sorted(passes&fails),long_runs=len(records),
                             conclusive_runs=sum(r["extended_evidence"] for r in records),run_ids=" ".join(r["run_id"] for r in records)))
    table("capacity-bounds.csv",["layout","highest_observed_passing_rps","lowest_observed_failing_rps_above","lowest_observed_failing_rps_any",
          "all_observed_failing_rps","rates_with_observed_client_slo_failure",
          "passing_and_failing_at_same_rps","long_runs","conclusive_runs","run_ids"],observed)
    table("quality.csv",["run_id","split","manifest","sha256","documents","questions","f1","nll_nats_per_token","questions_with_generation",
                         "questions_with_nll","questions_with_generation_and_nll","reference_tokens","contexts_cropped",
                         "delta_f1_points","delta_nll_nat_per_token","complete_paired_questions","paired_complete","within_point_tolerances","scoring_source"],quality)
    validation=[]
    qa_runs={q["run_id"]:q for q in quality}
    for path in sorted(RUNS.glob("*-validation-mixed/engine/score.json")):
        metric=json.loads(path.read_text())
        run=path.parent.parent
        prefix=run.name.removesuffix("-validation-mixed")
        if prefix=="A2-graph-sendlagecheck-02":
            prefix="A2-graph-raw-01"
        if prefix=="S1-static-validation-fixed-reconnect-01":
            prefix="S1-static-validation-02"
        q=next((qa_runs[prefix+suffix] for suffix in ("-validation-quality","-validation-quality-aux")
                if prefix+suffix in qa_runs),{})
        validation.append(dict(performance_run=run.name,performance_scope=metric["workload"],planned=metric["planned"],
            completed=metric["success"],passes=metric["passes"],send_valid=metric["send_valid"],matched_engine=metric["matched_engine"],
            quality_run=q.get("run_id"),quality_scope=("auxiliary-targeted" if q.get("run_id","").endswith("-aux") else "whole-service") if q else None,
            questions=q.get("questions"),documents=q.get("documents"),complete_qa_and_nll=q.get("questions_with_generation_and_nll"),
            f1=q.get("f1"),nll_nats_per_token=q.get("nll_nats_per_token"),performance_source=path.relative_to(ROOT).as_posix(),
            quality_source=q.get("scoring_source")))
    table("validation-comparison.csv",["performance_run","performance_scope","planned","completed","passes","send_valid","matched_engine","quality_run",
          "quality_scope","questions","documents","complete_qa_and_nll","f1","nll_nats_per_token","performance_source","quality_source"],validation)
    frozen_quality=list(frozen_index.quality_rows(RUNS))
    if frozen_quality:
        table("frozen-quality-pairs.csv",list(frozen_quality[0]),frozen_quality)
        if any(r["baseline"] for r in frozen_quality):
            evidence_row("frozen-quality-strata","按输入、参考答案和基线生成长度配对，索引长答案失分案例",
                         "report/frozen-quality-pairs.csv","python eval/frozen_quality_tables.py --out /tmp/moe-quality-strata")
    if quality_cases.build(ROOT):
        evidence_row("QA-long-reference","逐题展示长参考答案、上下文保留量及两个模型的自然回答",
                     "report/quality-cases.md","python report/quality_cases.py")
    table("per-change.csv",["id","change","parent","direct","mixed24","decode_2p5_short","extended_capacity",
          "paired_question_quality","bf16_reference_quality","e2e_run_ids","quality_run_ids","observed","invalid_runs","pending"],per)
    table("evidence-index.csv",["run_id","scope","local_path","recompute"],evidence)
    if gaps:
        table("gap-comparison.csv",list(gaps[0]),gaps)
    table("burst-recovery.csv",["run_id","scope","selected","selection_state","planned","routed","token_records","active_at_first_long","stalled_more_than_100ms",
          "p95_time_to_next_engine_token_us","gateway_peak_outstanding","last_route_to_last_gateway_end_s",
          "quiet_onset_after_last_route_s","quiet_confirmed_after_last_route_s","quiet_status","source"],bursts)


if __name__=="__main__":
    main()
    import sys
    sys.path.insert(0,str(ROOT/"analysis"))
    from link_impact import build
    build(ROOT)
