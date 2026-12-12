"""Render paired long-reference QA examples from completed score files only."""
import csv
import html
import json
from pathlib import Path

if __package__:
    from .frozen_index import quality_rows
else:
    from frozen_index import quality_rows


def cell(value, limit=110):
    text=" ".join(str(value).split())
    if len(text)>limit:
        text=text[:limit]+"…"
    return (html.escape(text,quote=False).replace("|","&#124;").replace("*","&#42;")
            .replace("`","&#96;").replace("[","&#91;").replace("]","&#93;"))


def comparisons(root):
    runs=root/"runs"
    reference=runs/"A0-reference-pairs-01/summary.csv"
    if reference.is_file():
        with reference.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["candidate"].startswith(("A1-reference-graph-","Q1-reference-graph-")):
                    source=row["scoring_source"]
                    yield row["split"],row["candidate"],row["baseline"],source,json.loads((root/source).read_bytes())
    for row in quality_rows(runs):
        if row["primary"] and row["baseline"]:
            source=row["source"]
            q=json.loads((root/source).read_bytes())["by_split"][row["split"]]
            yield row["split"],row["candidate"],row["baseline"],source,q


def build(root):
    header=["# 长参考答案的逐题对照","",
            "开发与验证分别列出原生 EP8 对照，正式阶段只展示已完成的留出集配对。"
            "每个清单按参考 token 数的第 75 百分位（含边界）选题，在完整配对中展示单题 F1 下降最多的至多三条。"
            "同一批原文可能出现在多个开发清单，不能累加题数。","",
            "单题 F1 使用所有参考答案中的最高分。表中展示第一条参考答案，教师强制也用这条答案。"
            "每格仅显示前 110 个字符，完整答案、其他参考和逐文档得分可从每组的原始分数链接按请求 ID 复核。"
            "输入保留量按上下文 token 计。选出的失分条目用于查看错误类型，整体判断取全组配对。",""]
    sections=[]
    for split,candidate,baseline,source,q in comparisons(root):
        count=q["questions"]
        pairs=q.get("complete_paired_questions",0)
        name={"holdout":"留出","validation":"验证","development":"开发"}[split]
        sections.extend([f"## {name} · `{candidate}` 对 `{baseline}`","",
                         f"[原始分数](../{source}) · {q['documents']} 篇原文 · {pairs}/{count} 题完整配对",""])
        if pairs!=count:
            sections.extend(["配对缺失，暂不摘录样例。",""])
            continue
        if "delta_f1_points" in q and q.get("delta_nll_nat_per_token") is not None:
            sections.extend([f"全组 F1 变化 {q['delta_f1_points']:+.3f} 分，"
                             f"NLL 变化 {q['delta_nll_nat_per_token']:+.5f} nat/token。",""])
        cases=q.get("largest_long_reference_f1_losses")
        if not cases:
            sections.extend(["未记录长参考答案的失分样例。",""])
            continue
        sections.extend(["| 请求 ID | 参考 token | 输入保留 / 原长 | 单题 F1 变化 | 第一条参考 | 对照回答 | 候选回答 |",
                         "|---|---:|---:|---:|---|---|---|"])
        for case in cases:
            if case["delta_f1"]>=0:
                raise ValueError(f"expected negative single-question change in {source}")
            retained=case.get("kept_context_tokens")
            total=case.get("source_context_tokens")
            fields=[case["request_id"],case["answer_tokens"],
                    f"{retained}/{total}" if retained is not None and total else "未知",
                    f'{case["delta_f1"]:+.2f}',case["references"][0],case["base_pred"],case["pred"]]
            sections.append("| "+" | ".join(map(cell,fields))+" |")
        sections.append("")
    if sections:
        out=root/"report/quality-cases.md"
        out.write_text("\n".join(header+sections),encoding="utf-8")
        return out


if __name__=="__main__":
    build(Path(__file__).resolve().parents[1])
