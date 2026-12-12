"""Describe only the observed, matched holdout. Never fill missing first-run scores."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT/"report"
RUNS = ROOT/"runs"
TAGS = {"A0t2":"A0-t2", "A1":"A1-t1", "B":"B-t1"}


def index(file):
    entries = [json.loads(s) for s in file.open(encoding="utf8") if s.strip()]
    data = {x["request_id"]: x for x in entries}
    if len(data)!=len(entries) or len(data)!=55:
        raise ValueError("expected 55 unique questions")
    return data


def validate(plan, rows):
    if plan.keys()!=rows.keys():
        raise ValueError("different holdout questions")
    for key, item in rows.items():
        prompt=plan[key]
        if (any(prompt[k]!=item[k] for k in ("doc_id","sample_id","answers","input_tokens")) or
                item["prefix_sha256"]!=prompt["prompt_ids_sha256"] or item["status"]!="success"
                or item["n_ref"]!=len(item["answer_ids"]) or item["n_ref"]<=0
                or not math.isfinite(item["nll_sum"]) or item["finish_reason"] not in {"stop","length"}):
            raise ValueError("missing or mismatched answer in "+key)


def summarise(rows):
    docs = {x["doc_id"] for x in rows}
    return (mean(mean(x["f1"] for x in rows if x["doc_id"]==doc) for doc in docs),
            sum(x["nll_sum"] for x in rows)/sum(x["n_ref"] for x in rows))


def main():
    plan_file=RUNS/"frozen-01/quality-inputs/holdout.jsonl"
    plan=index(plan_file)
    sha=hashlib.sha256(plan_file.read_bytes()).hexdigest()
    contract=hashlib.sha256((RUNS/"frozen-01/contract.json").read_bytes()).hexdigest()
    data={}
    sources=[]
    for label,tag in TAGS.items():
        folder=RUNS/f"heldout-{contract[:8]}-{tag}-quality"
        meta=json.loads((folder/"full-summary.json").read_bytes())
        if meta["config"]["contract_sha256"]!=contract or meta["manifest_sha256"]["holdout"]!=sha:
            raise ValueError("wrong frozen protocol")
        path=folder/"holdout/quality-rows.jsonl"
        rows=index(path)
        validate(plan,rows)
        f,n=summarise(list(rows.values()))
        checks=meta["by_split"]["holdout"]
        if not math.isclose(f,checks["f1"]) or not math.isclose(n,checks["nll_nats_per_token"]):
            raise ValueError("inconsistent aggregate")
        data[label]=rows
        sources.append(f"[{label} 逐题记录](../{path.relative_to(ROOT).as_posix()})")
    ids=list(plan)
    docs={p["doc_id"] for p in plan.values()}
    matrix=[]
    for key in ids:
        p=plan[key]
        record=dict(request_id=key,doc_id=p["doc_id"],source_context=p["source_context_tokens"],
                    kept_context=p["used_context_tokens"],reference_tokens=data["A1"][key]["n_ref"])
        for label,rows in data.items():
            x=rows[key]
            if x["answer_ids"]!=data["A1"][key]["answer_ids"]:
                raise ValueError("different teacher-forced answers")
            for field in ("f1","nll_sum","completion_tokens","finish_reason"):
                record[f"{label}_{field}"]=x[field]
        record["same_text_A1_B"]=data["A1"][key]["prediction"]==data["B"][key]["prediction"]
        matrix.append(record)
    cropped=sum(r["kept_context"]<r["source_context"] for r in matrix)
    limited={name:sorted(k for k in ids if rows[k]["finish_reason"]=="length") for name,rows in data.items()}
    if len(docs)!=37 or any(v!=["holdout-qa-40","holdout-qa-45"] for v in limited.values()):
        raise ValueError("review holdout context or output lengths")
    with (REPORT/"holdout-by-question.csv").open("w",encoding="utf-8-sig",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(matrix[0]))
        writer.writeheader()
        writer.writerows(matrix)
    lines=["# 质量变化来自哪些问题", "",
           f"三次完整留出观测使用同一批 {len(docs)} 篇文档、{len(ids)} 道题和 {sum(x['reference_tokens'] for x in matrix)} 个参考 token。"
           f"其中 {cropped} 道题的输入原文有裁切。三组各有 53 条回答由模型结束，另两条均为第 40、45 号请求，"
           "达到 128 token 上限。整条回复收全不保证模型已经把答案写完。A0t2 是 BF16 断连后的独立复测。", "",
           "| 比较 | F1 上升 / 不变 / 下降（题） | 文本完全相同 | 文档 F1 差 | 每次去掉一篇文档后的 F1 差范围 |",
           "|---|---:|---:|---:|---:|"]
    cases=[]
    for a,b in (("A1","B"),("A0t2","A1"),("A0t2","B")):
        x,y=data[a],data[b]
        delta={k:y[k]["f1"]-x[k]["f1"] for k in ids}
        paired={d:mean(delta[k] for k in ids if plan[k]["doc_id"]==d) for d in sorted(docs)}
        loo=[mean(v for d,v in paired.items() if d!=omit) for omit in paired]
        same=sum(x[k]["prediction"]==y[k]["prediction"] for k in ids)
        wins=sum(v>0 for v in delta.values())
        losses=sum(v<0 for v in delta.values())
        lines.append(f"| {a} → {b} | {wins} / {len(ids)-wins-losses} / {losses} | {same}/{len(ids)} | "
                     f"{mean(paired.values()):+.3f} | {min(loo):+.3f} 至 {max(loo):+.3f} |")
        for select in (min,max):
            k=select(delta,key=delta.get)
            l,r=x[k],y[k]
            cases.append(f"| {a} → {b} | {k} | {l['n_ref']} | {l['completion_tokens']} → {r['completion_tokens']} | "
                         f"{l['f1']:.2f} → {r['f1']:.2f} | {l['context_kept_tokens']}/{l['context_original_tokens']} |")
    lines+=["","每篇文档先把所属题目的 F1 取均值，再对文档等权平均。逐篇剔除用来查看单篇的影响，"
            "没有改变主结果的分母，也不能替代[文档重采样区间](质量复核.md)。词级 F1 相等时文本仍可能不同。", "",
            "## 每个比较各看一条最大失分和最大增分", "",
            "| 比较 | 请求编号 | 参考 token | 生成 token | 单题 F1 | 原文保留 token |",
            "|---|---|---:|---:|---:|---:|", *cases, "",
            "按请求编号打开下方两份记录，逐条对照 prediction、answers 和 finish_reason。"
            "这些例子按变化量挑选，不能当成平均效果。相同 W4 权重也可能得到不同的生成文本，现有记录不能把差异唯一归因于某个算子。", "",
            "[逐题数值](holdout-by-question.csv) · "+" · ".join(sources)+" · [复算程序](../analysis/holdout_cases.py)"]
    (REPORT/"留出逐题比较.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(len(ids),"holdout questions checked across",len(data),"deployments")


if __name__=="__main__":
    main()
