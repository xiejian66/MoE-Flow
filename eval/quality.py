"""Document-macro Chinese QA F1, token-weighted NLL, and paired document bootstrap."""
import argparse
from collections import Counter, defaultdict
import json
import math
import random
import statistics as st
import string
from pathlib import Path

import jieba
from score import index, load, percentile


PUNCT = string.punctuation + "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏."


def words(text):
    table = str.maketrans("", "", PUNCT)
    normalized = ("".join(t.lower().translate(table).split()) for t in jieba.cut(text))
    return Counter(t for t in normalized if t)


def f1(pred, answer):
    p, a = words(pred), words(answer)
    both = sum((p & a).values())
    return 200 * both / (sum(p.values()) + sum(a.values())) if both else 0.


def documents(samples):
    docs = defaultdict(list)
    for row in samples:
        docs[row["doc_id"]].append(row)
    return [{"doc_id":k, "questions":len(rs), "f1":st.mean(r["f1"] for r in rs),
             "nll_sum":sum(r["nll_sum"] for r in rs if r["nll_sum"] is not None),
             "n":sum(r["n_ref"] for r in rs), "n_nll_questions":sum(r["n_ref"]>0 for r in rs)}
            for k,rs in sorted(docs.items())]


def aggregate(docs):
    n = sum(r["n"] for r in docs)
    return {"documents":len(docs), "questions":sum(r["questions"] for r in docs),
            "f1":st.mean(r["f1"] for r in docs), "nll_nats_per_token":sum(r["nll_sum"] for r in docs)/n if n else None,
            "reference_tokens":n, "questions_with_nll":sum(r["n_nll_questions"] for r in docs)}


def main(a):
    plan, clients = index(load(a.manifest)), index(load(a.client))
    nll = index(load(a.nll)) if a.nll else {}
    rows = []
    for rid, p in plan.items():
        c = clients.get(rid, {})
        pred = "".join(chunk["text"] for chunk in c.get("chunks", [])) if c.get("status")=="success" else ""
        q = nll.get(rid, {})
        if q and (q["prefix_sha256"] != p["prompt_ids_sha256"] or q["doc_id"] != p["doc_id"]):
            raise ValueError(f"NLL manifest mismatch: {rid}")
        nref=0
        if q.get("nll_sum") is not None:
            lps=q.get("reference_logprobs",[])
            nref=q.get("answer_tokens",0)
            if (not nref or nref!=len(q.get("answer_ids",[])) or nref!=len(lps) or
                any(not math.isfinite(lp) or lp>1e-5 for lp in lps) or
                not math.isclose(q["nll_sum"],-sum(lps),rel_tol=1e-9,abs_tol=1e-9)):
                raise ValueError(f"incomplete or inconsistent reference-token logprobs: {rid}")
        rows.append({"request_id":rid,"doc_id":p["doc_id"],"sample_id":p["sample_id"],
                     "prefix_sha256":p["prompt_ids_sha256"],"answer_ids":q.get("answer_ids"),
                     "f1":max(f1(pred,t) for t in p["answers"]), "prediction":pred,"answers":p["answers"],
                     "nll_sum":q.get("nll_sum"), "n_ref":nref,
                     "reference_characters":len(p["answers"][0]),
                     "context_original_tokens":p.get("source_context_tokens"),"context_kept_tokens":p.get("used_context_tokens"),
                     "input_tokens":p["input_tokens"],"completion_tokens":c.get("usage",{}).get("completion_tokens"),
                     "finish_reason":c.get("finish_reason"),"status":c.get("status","missing")})
    docs = documents(rows)
    result = aggregate(docs)
    result["per_document"]=[dict(doc_id=d["doc_id"],questions=d["questions"],f1=d["f1"],
                                  reference_tokens=d["n"],questions_with_nll=d["n_nll_questions"],
                                  nll_nats_per_token=d["nll_sum"]/d["n"] if d["n"] else None) for d in docs]
    result["questions_with_generation"]=sum(r["status"]=="success" for r in rows)
    result["questions_with_generation_and_nll"]=sum(r["status"]=="success" and r["n_ref"]>0 for r in rows)
    result["incomplete_observations"]=[{"request_id":r["request_id"],"generation_status":r["status"],
                                    "nll_observed":r["n_ref"]>0} for r in rows if r["status"]!="success" or r["n_ref"]==0]
    retained=[r["context_kept_tokens"]/r["context_original_tokens"] for r in rows if r["context_original_tokens"]]
    result["context_truncation"]={"questions_with_counts":len(retained),"cropped":sum(v<1 for v in retained),
                                  "median_fraction_kept":st.median(retained) if retained else None,
                                  "min_fraction_kept":min(retained,default=None)}
    result["generation_termination"]=dict(Counter(r["finish_reason"] or r["status"] for r in rows))
    result["by_input"] = {label:aggregate(documents(group)) for label,group in
                          [(label,[r for r in rows if (r["input_tokens"]<=2048)==short])
                           for label,short in [("1-2048", True),("2049+",False)]] if group}
    result["by_output"] = {label:aggregate(documents(group)) for label,group in
                           [(label,[r for r in rows if r["completion_tokens"] is not None and
                            low<=r["completion_tokens"]<=high]) for label,low,high in
                            [("0-32",0,32),("33-128",33,128),("129+",129,10**9)]] if group}
    result["by_reference_tokens"] = {}
    for label,lo,hi in [("1-8",1,8),("9-16",9,16),("17-32",17,32),("33+",33,math.inf)]:
        group=[r for r in rows if lo<=r["n_ref"]<=hi]
        if group:
            result["by_reference_tokens"][label]=aggregate(documents(group))
    if a.base:
        result["baseline_rows"]=str(a.base)
        originals=load(a.base)
        base=index(originals)
        if base.keys()!=plan.keys():
            by_sample={r["sample_id"]:r for r in originals}
            if len(by_sample)!=len(originals) or any(p["sample_id"] not in by_sample for p in plan.values()):
                raise ValueError("no unique baseline sample for every candidate")
            base={rid:by_sample[p["sample_id"]] for rid,p in plan.items()}
            result["baseline_id_mapping"]=[
                dict(request_id=rid,baseline_request_id=base[rid]["request_id"],sample_id=p["sample_id"],
                     prompt_sha256=p["prompt_ids_sha256"]) for rid,p in plan.items()]
        if base.keys()!=plan.keys() or any(base[r["request_id"]]["prefix_sha256"]!=r["prefix_sha256"] or
            base[r["request_id"]]["doc_id"]!=r["doc_id"] or base[r["request_id"]]["sample_id"]!=r["sample_id"] or
            base[r["request_id"]]["answers"]!=r["answers"] or
            (r["answer_ids"] is not None and base[r["request_id"]]["answer_ids"] is not None and
             base[r["request_id"]]["answer_ids"]!=r["answer_ids"]) for r in rows):
            raise ValueError("paired comparison requires identical question and reference token IDs")
        bdocs = documents(base.values())
        bsummary = aggregate(bdocs)
        for d,prior in zip(result["per_document"],bdocs):
            if d["doc_id"]!=prior["doc_id"]:
                raise ValueError("document mismatch after question pairing")
            d["delta_f1_points"]=d["f1"]-prior["f1"]
            matched=(d["questions_with_nll"]==prior["n_nll_questions"]==d["questions"] and
                     d["reference_tokens"]==prior["n"] and prior["n"]>0)
            d["delta_nll_nat_per_token"]=d["nll_nats_per_token"]-prior["nll_sum"]/prior["n"] if matched else None
        complete = (result["questions_with_nll"] == result["questions"] and
                    bsummary["questions_with_nll"] == result["questions"] and
                    all(r["status"]=="success" for r in rows) and
                    all(r["status"]=="success" for r in base.values()))
        result["paired_complete"] = complete
        result["complete_paired_questions"]=sum(r["status"]==base[r["request_id"]]["status"]=="success" and
                    r["n_ref"]>0 and base[r["request_id"]]["n_ref"]==r["n_ref"] for r in rows)
        result["delta_f1_points"] = result["f1"] - bsummary["f1"]
        result["delta_nll_nat_per_token"] = (result["nll_nats_per_token"] - bsummary["nll_nats_per_token"]
                                             if complete else None)
        result["within_point_tolerances"] = (result["delta_f1_points"]>=-1 and
                                             result["delta_nll_nat_per_token"]<=.01) if complete else None
        rng = random.Random(20261211)
        deltas = {"f1":[], "nll_nats_per_token":[]}
        for _ in range(2000):
            ids=rng.choices(range(len(docs)),k=len(docs))
            b=aggregate([bdocs[i] for i in ids])
            x=aggregate([docs[i] for i in ids])
            for k in deltas:
                if (complete or k=="f1") and x[k] is not None and b[k] is not None:
                    deltas[k].append(x[k]-b[k])
        result["paired_delta_95pct_document_bootstrap"] = {
            k:[percentile(vals,.025),percentile(vals,.975)] for k,vals in deltas.items()}
        observed=[r for r in rows if r["n_ref"]>0]
        reference_cut=percentile([r["n_ref"] for r in observed],.75)
        groups=[(r["f1"]-base[r["request_id"]]["f1"],r) for r in observed if r["n_ref"]>=reference_cut]
        result["largest_long_reference_f1_losses"]=[
            {"request_id":r["request_id"],"doc_id":r["doc_id"],"answer_tokens":r["n_ref"],"delta_f1":d,
             "pred":r["prediction"],"base_pred":base[r["request_id"]]["prediction"],"references":r["answers"],
             "kept_context_tokens":r["context_kept_tokens"],"source_context_tokens":r["context_original_tokens"]}
            for d,r in sorted(groups,key=lambda t:t[0])[:3] if d<0]
    a.rows.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("client",type=Path)
    p.add_argument("--nll",type=Path)
    p.add_argument("--rows",type=Path,required=True)
    p.add_argument("--base",type=Path)
    main(p.parse_args())
