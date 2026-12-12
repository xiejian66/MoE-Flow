"""Reconcile the immutable deployment manifests, trial journals and per-attempt scores."""
from collections import defaultdict
import json
from pathlib import Path
import statistics


def lines(path):
    if path.is_file():
        raw=path.read_bytes()
        for line in raw.splitlines(keepends=True):
            if line.strip() and line.endswith(b"\n"):
                yield json.loads(line)


def load_journals(root,contracts,fields):
    attempts={}
    expected=[]
    for digest,contract in contracts.values():
        labels=[*contract["variants"],*contract.get("simple_controls",{})]
        slots=set()
        chosen=set()
        for phase,folder,items,target_labels in (
            ("primary","paired",contract["manifests"],labels),
            ("challenge","challenge",contract["challenge_manifests"],["A2","B"])):
            path=root/(folder+"-"+digest[:12])/"results.jsonl"
            for i,item in enumerate(items,1):
                order=contract.get("high_load_repeats",{}).get("order")
                for label in (order[i-1] if phase=="challenge" and order else target_labels):
                    key=(phase,i,label,"steady-decode")
                    slots.add(key)
                    expected.append(dict(contract_sha256=digest,phase=phase,profile="steady-decode",round=i,
                                         variant=label,offered_rps=item["offered_rps"],manifest_sha256=item["sha256"]))
            for entry in lines(path):
                rid=entry["run_id"]
                info=fields(rid,entry["manifest_sha256"],contracts)
                key=(phase,entry["round"],entry["label"],"steady-decode")
                if (not info or key not in slots or info["contract_sha256"]!=digest or
                    (info["phase"],info["round"],info["variant"],info["profile"])!=key):
                    raise ValueError(f"journal and registered service disagree: {rid}")
                valid=bool(entry.get("send_valid") and entry.get("matched_engine") and not entry.get("error"))
                if rid in attempts or (valid and key in chosen):
                    raise ValueError(f"duplicate paired timing or run identity: {rid}")
                if valid:
                    chosen.add(key)
                attempts[rid]=dict(run_id=rid,**info,manifest_sha256=entry["manifest_sha256"],
                    selected=valid,journal_valid=valid,error=entry.get("error"),journal=str(path.relative_to(root.parent)))
        for label in labels:
            for name,item in contract["supplementary_manifests"].items():
                expected.append(dict(contract_sha256=digest,phase="supplementary",profile=name,round=None,
                    variant=label,offered_rps=contract["supplementary_workload_protocol"]["low_rps"] if name=="low" else None,
                    manifest_sha256=item["sha256"]))
        path=root/("supplementary-"+digest[:12])/"results.json"
        if not path.exists():
            continue
        result=json.loads(path.read_bytes())
        if result["contract_sha256"]!=digest:
            raise ValueError(f"supplementary contract digest mismatch: {path}")
        for label,suite in result["layouts"].items():
            first={}
            for entry in suite["attempts"]:
                rid=entry["run_id"]
                name=rid.rsplit("-",1)[-1]
                sha=contract["supplementary_manifests"][name]["sha256"]
                info=fields(rid,sha,contracts)
                if (not info or info["variant"]!=label or info["contract_sha256"]!=digest or
                    info["phase"]!="supplementary" or rid in attempts):
                    raise ValueError(f"unexpected supplementary service or duplicate attempt: {rid}")
                if entry["valid"]:
                    first.setdefault(name,rid)
                attempts[rid]=dict(run_id=rid,**info,manifest_sha256=sha,selected=suite["selected"].get(name)==rid,
                    journal_valid=entry["valid"],error=None,journal=str(path.relative_to(root.parent)))
            if first!=suite["selected"]:
                raise ValueError(f"supplementary results differ from the first valid timing: {label}")
    return attempts,expected


def classify(score,entry):
    valid=bool(score.get("send_valid") and score.get("matched_engine"))
    if entry and not entry["error"] and valid!=entry["journal_valid"]:
        raise ValueError(f"journal validity differs from the reported score: {entry['run_id']}")
    if entry and entry["error"]:
        state="error"
    elif not valid:
        state=("invalid_send" if not score.get("send_valid") else "unmatched_engine")
    elif not entry:
        state="pending_journal"
    else:
        state="selected" if entry["selected"] else "extra_valid"
    return dict(measurement_valid=valid,selected=state=="selected",selection_state=state)


def summarize(overall,attempts,expected,table):
    scores={s["run_id"]:s for s in overall if s.get("phase")}
    if not expected and not scores:
        return
    columns=["run_id","contract_sha256","phase","profile","round","variant","layout","configuration",
             "attempt","offered_rps","manifest_sha256","planned","success","passes","send_valid","matched_engine",
             "measurement_valid","selected","selection_state","drain_confirmed","mean_progressing","peak_progressing",
             "progressing_k90_estimate","coverage_k64","coverage_k128","coverage_k256",
             "coverage_lower_k64","coverage_lower_k128","coverage_lower_k256","accepted_levels","error","source","journal"]
    rows=[]
    by_slot=defaultdict(list)
    def slot(s):
        return tuple(s.get(k) for k in ("contract_sha256","phase","profile","round","variant"))
    for rid in sorted(attempts.keys()|scores.keys()):
        row={**attempts.get(rid,{}),**scores.get(rid,{})}
        if rid not in scores:
            row.update(selected=False,selection_state="error" if row.get("error") else "missing_score")
        rows.append(row)
        by_slot[slot(row)].append(row)
    table("frozen-attempts.csv",columns,rows)
    selected={}
    for item in expected:
        records=by_slot[slot(item)]
        kept=[r for r in records if r["selected"]]
        if len(kept)>1:
            raise ValueError(f"ambiguous registered timing: {item}")
        item.update(attempts=len(records),invalid_attempts=sum(r["selection_state"] in
                    ("error","invalid_send","unmatched_engine","missing_score") for r in records),
                    selected_run_id=kept[0]["run_id"] if kept else None,
                    status="selected" if kept else "unresolved" if records else "pending")
        if kept:
            selected[slot(item)]=kept[0]
    if expected:
        table("frozen-schedule.csv",list(expected[0]),expected)
    pairs=[]
    metrics=("goodput_rps","pass_ratio","p95_tpot_us","p95_of_request_itl_p95_us",
             "p95_of_request_chunk_p95_us","short_p95_ttft_us","long_p95_ttft_us",
             "output_tokens_s","mean_progressing","peak_progressing","progressing_k90_estimate",
             "coverage_k64","coverage_k128","coverage_k256","coverage_lower_k64","coverage_lower_k128","coverage_lower_k256")
    groups=defaultdict(list)
    for key,control in selected.items():
        if key[-1]=="B":
            continue
        candidate=selected.get((*key[:-1],"B"))
        if not candidate:
            continue
        if control["manifest_sha256"]!=candidate["manifest_sha256"] or control["planned"]!=candidate["planned"]:
            raise ValueError("comparison crosses arrival contracts")
        for metric in metrics:
            a,b=control.get(metric),candidate.get(metric)
            if a is None or b is None:
                continue
            row={k:control.get(k) for k in ("contract_sha256","phase","profile","offered_rps","round")}
            row.update(control=key[-1],metric=metric,control_run=control["run_id"],candidate_run=candidate["run_id"],
                       control_value=a,candidate_value=b,difference=b-a)
            pairs.append(row)
            groups[(*key[:3],control.get("offered_rps"),key[-1],metric)].append(b-a)
    aggregate=[]
    for (digest,phase,profile,rate,control,metric),diffs in groups.items():
        aggregate.append(dict(contract_sha256=digest,phase=phase,profile=profile,offered_rps=rate,
            control=control,metric=metric,paired_rounds=len(diffs),mean_difference=statistics.mean(diffs),
            min_difference=min(diffs),max_difference=max(diffs)))
    if pairs:
        table("frozen-paired-differences.csv",list(pairs[0]),pairs)
        table("frozen-paired-summary.csv",list(aggregate[0]),aggregate)


def quality_rows(root):
    for path in sorted(root.glob("heldout-*-t1-quality/full-summary.json")):
        summary=json.loads(path.read_bytes())
        digest=summary["config"]["contract_sha256"]
        if path.parent.name.split("-")[1]!=digest[:8]:
            raise ValueError(f"invalid QA identity: {path}")
        job=json.loads((path.parent/"quality-run.json").read_bytes())
        base=Path(job["base"]).name if job.get("base") else None
        yield from quality_split_rows(root,path,summary,digest,base,path.parent.name)
    paths=set(root.glob("*/quality-comparison.json"))|set(root.glob("supplementary-*/*/quality-comparison.json"))
    for path in sorted(paths):
        obj=json.loads(path.read_bytes())
        yield from quality_split_rows(root,path,obj,obj["contract_sha256"],
                                      Path(obj["baseline"]).name,Path(obj["candidate"]).name)


def quality_split_rows(root,path,obj,digest,base,candidate):
    for split,q in obj["by_split"].items():
        ci=q.get("paired_delta_95pct_document_bootstrap",{})
        yield dict(baseline=base,candidate=candidate,split=split,primary=split==obj["primary_split"],
            contract_sha256=digest,manifest_sha256=obj["manifest_sha256"][split],questions=q["questions"],
            documents=q["documents"],complete_pairs=q.get("complete_paired_questions"),
            complete_observations=q.get("questions_with_generation_and_nll"),
            f1=q["f1"],nll=q["nll_nats_per_token"],delta_f1=q.get("delta_f1_points"),
            delta_nll=q.get("delta_nll_nat_per_token"),f1_ci=ci.get("f1"),nll_ci=ci.get("nll_nats_per_token"),
            within_point_tolerances=q.get("within_point_tolerances"),source=path.relative_to(root.parent).as_posix())
