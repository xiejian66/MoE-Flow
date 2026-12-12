"""Audit generation and reference coverage before reporting quality.

Keep the closed original BF16 run and the separately authorized diagnostic replay
in separate rows. This never chooses between responses based on model output.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/"runs"
REPORT=ROOT/"report"
sys.path.insert(0,str(ROOT/"eval"))
from frozen_pair import pair
from quality import aggregate, documents
from score import load, index
from verify_quality import check_retries


def read(file):
    return json.loads(file.read_bytes())


def observed(stats):
    n=stats["questions"]
    g=stats["questions_with_generation"]
    p=stats["questions_with_nll"]
    both=stats["questions_with_generation_and_nll"]
    if not 0<=max(0,g+p-n)<=both<=min(g,p)<=max(g,p)<=n:
        raise ValueError("question counts inconsistent")
    return dict(documents=stats["documents"],questions=n,generation=g,likelihood=p,complete=both,
                f1=stats["f1"] if n==g else None,nll=stats["nll_nats_per_token"] if n==p else None)


def audit(folder,digest,inputs):
    summary=read(folder/"full-summary.json")
    if (summary["config"]["contract_sha256"]!=digest or summary["unique_questions"]!=200
            or summary["primary_split"]!="holdout" or set(summary["by_split"])!={"development","validation","holdout"}):
        raise ValueError("unexpected QA trial")
    docs=set()
    ids=set()
    rows=[]
    records=[]
    for split,stats in summary["by_split"].items():
        file=inputs/f"{split}.jsonl"
        sha=hashlib.sha256(file.read_bytes()).hexdigest()
        d=folder/split
        if sha!=summary["manifest_sha256"][split] or sha!=read(d/"client-meta.json")["manifest_sha256"]:
            raise ValueError("manifest changed")
        plan=index(load(file))
        questions=index(load(d/"quality-rows.jsonl"))
        if plan.keys()!=questions.keys() or len(plan)!=stats["questions"]:
            raise ValueError("scored IDs changed")
        samples={x["sample_id"] for x in plan.values()}
        split_docs={x["doc_id"] for x in plan.values()}
        if ids & samples or len(samples)!=len(plan) or docs & split_docs:
            raise ValueError("overlapping documents or questions")
        ids.update(samples)
        docs.update(split_docs)
        retry={}
        for name in ("client","nll"):
            retry[name+"_retries"]=check_retries(d,plan,name,d/f"{name}-quality-merged.jsonl")
        counts=observed(stats)
        for rid,x in questions.items():
            item=plan[rid]
            if (x["prefix_sha256"],x["doc_id"],x["sample_id"])!=(item["prompt_ids_sha256"],item["doc_id"],item["sample_id"]):
                raise ValueError("question or prefix changed")
        values=list(questions.values())
        flag=lambda v: v["status"]=="success"
        if (sum(flag(x) for x in values)!=counts["generation"] or
                sum(x["n_ref"]>0 for x in values)!=counts["likelihood"] or
                sum(flag(x) and x["n_ref"]>0 for x in values)!=counts["complete"]):
            raise ValueError("coverage disagrees with per-question records")
        rows.append(dict(split=split,**counts,**retry))
        records.extend(values)
    all_counts=aggregate(documents(records))
    all_counts.update(summary["complete_observations"])
    if len(ids)!=200 or len(docs)!=summary["unique_documents"] or any(
            sum(x[k] for x in rows)!=observed(all_counts)[k] for k in ("generation","likelihood","complete")):
        raise ValueError("different complete-observation totals")
    rows.append(dict(split="all",**observed(all_counts),
                     **{k:sum(x[k] for x in rows) for k in ("nll_retries","client_retries")}))
    return rows


def paired_record(title, kind, path, summary, split="holdout"):
    q=summary["by_split"][split]
    n=q["complete_paired_questions"]
    valid=n==q["questions"]
    if bool(q["paired_complete"])!=valid:
        raise ValueError("paired indicator disagrees with count")
    if valid and q["delta_nll_nat_per_token"] is None:
        raise ValueError("paired NLL missing")
    ci=q["paired_delta_95pct_document_bootstrap"]
    return dict(label=title,scope=kind,split=split,paired=n,questions=q["questions"],
                df1=q["delta_f1_points"] if valid else None,
                dnll=q["delta_nll_nat_per_token"] if valid else None,
                f1_ci=ci["f1"] if valid else None,nll_ci=ci["nll_nats_per_token"] if valid else None,
                within=q["within_point_tolerances"] if valid else None,source=path.relative_to(ROOT).as_posix())


def show(x,n,signed=False):
    return "—" if x is None else format(x,("+" if signed else "")+"."+str(n)+"f")


def report(data):
    lines=["# 质量比较先核对哪些问题确实有回答", "",
           "正式输入有 140 篇原文、200 道题。下表按完整请求统计。全量含参与过开发和选择的原文，判断泛化只看留出的 37 篇原文、55 道题。每题先核对自然回答，再对同一前缀和第一条参考答案的 token 计算平均负对数似然。F1 按文档等权平均，NLL 按参考 token 数加权。", "",
           "| 方案 | 范围 | 应有 | 收到回答 | 得到概率 | 两者齐全 | F1 分 | NLL nat/token |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for item in data["observations"]:
        if item["split"] not in ("all","holdout"):
            continue
        label="全量" if item["split"]=="all" else "留出"
        lines.append(f"| [{item['label']}](../{item['source']}) | {label} | {item['questions']} | {item['generation']} | "
                     f"{item['likelihood']} | {item['complete']} | {show(item['f1'],3)} | {show(item['nll'],5)} |")
    lines += ["","缺失的生成或参考概率不填成模型零分。相应指标观测齐全后才在此展示。底层评分文件另保留原始失败记分，用来复现当时运行。", "",
              "## 同一批留出问题的比较", "",
              "变化量取后者减前者。F1 允许最多下降 1 分，NLL 允许最多上升 0.01 nat/token。括号内是文档配对重采样 2,000 次的 95% 区间。工程判定按原先约定的点估计，区间跨线时仍有不确定性。", "",
              "| 比较 | 证据类型 | 可用题数 | F1 变化 | NLL 变化 | 点估计 |",
              "|---|---|---:|---|---|---|"]
    for p in data["comparisons"]:
        if p["split"]!="holdout":
            continue
        def interval(key,ci,n):
            return "—" if p[key] is None else show(p[key],n,True)+"（"+" 至 ".join(show(x,n,True) for x in p[ci])+"）"
        verdict={True:"通过",False:"超线",None:"缺测"}[p["within"]]
        lines.append(f"| [{p['label']}](../{p['source']}) | {p['scope']} | {p['paired']}/{p['questions']} | "
                     f"{interval('df1','f1_ci',3)} | {interval('dnll','nll_ci',5)} | {verdict} |")
    lines+=["","**为什么单列 BF16 复测。** 首次 A0 的 200 题只收到 25 条自然回答，所有 600 次参考概率调用含两轮重试都遇到传输错误。原记录全部保留。"
            "[复测安排](../runs/server-budget-1212/quality-recheck.json)在发现故障后另行登记，使用同一份清单、模型、打分和重试次数。复测单独启动服务，首测与复测不合并。"
            "A1 指专家 W4 八卡，B 指同一套 W4 权重的六加二分流。A1 与 B 之间的比较不依赖 A0。", "",
            "[逐组计数与重试](quality-coverage.csv) · [所有分组的配对结果](quality-review.json) · [重试复算](quality-verification.csv) · [原验证集](reference-quality.md) · [开发失分实例](quality-cases.md) · [留出逐题比较](留出逐题比较.md)",
            "","本机运行 `python analysis/quality_review.py`。此命令只读取已回收的问答和参考概率。"]
    return "\n".join(lines)+"\n"


def main():
    digest=hashlib.sha256((RUNS/"frozen-01/contract.json").read_bytes()).hexdigest()
    inputs=RUNS/"frozen-01/quality-inputs"
    folders={key:RUNS/f"heldout-{digest[:8]}-{name}-t{attempt}-quality"
             for key,name,attempt in [("A0 首次","A0",1),("A1","A1",1),("B","B",1),
                                       ("A0 复测","A0",2),("A2","A2",1)]}
    folders={k:p for k,p in folders.items() if (p/"full-summary.json").is_file()}
    observations=[]
    comparisons=[]
    for label,p in folders.items():
        path=p/"full-summary.json"
        for row in audit(p,digest,inputs):
            observations.append(dict(label=label,**row,source=path.relative_to(ROOT).as_posix()))
        if label in ("A1","B","A2"):
            base="A0 首次" if label=="A1" else "A1"
            actual=Path(read(p/"quality-run.json")["base"]).name
            if actual!=folders[base].name:
                raise ValueError("wrong parent")
            for split in ("development","validation","holdout"):
                comparisons.append(paired_record(f"{base} → {label}","首次",path,read(path),split))
    for base in ("A0 首次","A0 复测"):
        for label in ("A1","B","A2"):
            if base not in folders or label not in folders or (label=="A1" and base=="A0 首次"):
                continue
            recovery=base=="A0 复测"
            dest=RUNS/(("quality-recheck-" if recovery else "supplementary-")+digest[:12])/f"{label}-vs-A0"
            path=dest/"quality-comparison.json"
            if not path.is_file():
                pair(inputs,folders[base],folders[label],dest)
            result=read(path)
            if (Path(result["baseline"]).name!=folders[base].name or Path(result["candidate"]).name!=folders[label].name
                    or result["contract_sha256"]!=digest):
                raise ValueError("BF16 pair mismatch")
            for split in ("development","validation","holdout"):
                comparisons.append(paired_record(f"{base} → {label}","补充" if recovery else "首次",path,result,split))
    if not observations:
        raise ValueError("no completed QA suites")
    data=dict(contract_sha256=digest,observations=observations,comparisons=comparisons)
    with (REPORT/"quality-coverage.csv").open("w",encoding="utf-8-sig",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(observations[0]))
        writer.writeheader()
        writer.writerows(observations)
    (REPORT/"quality-review.json").write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    (REPORT/"质量复核.md").write_text(report(data),encoding="utf8")
    print("audited",len(folders),"whole QA runs and",len(comparisons),"comparisons by split")


if __name__=="__main__":
    main()
