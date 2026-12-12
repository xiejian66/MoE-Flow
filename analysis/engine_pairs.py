"""Audit a secondary server cohort without changing any WSL service result."""
from bisect import bisect_left
import csv
import hashlib
import json
from statistics import median

from realized_load import REPORT, RUNS, index, load, percentile


def cohort(records, routes, tokens):
    ticks=sorted(x["server_us"] for x in routes.values())
    result={}
    for rid,record in records.items():
        row=tokens.get(rid)
        if not row or row["finish_reason"]!="length" or len(row["token_times_us"])!=256:
            if record["status"]=="success":
                raise ValueError("unmatched WSL success")
            continue
        route=routes[rid]
        t=route["server_us"]
        stamp=row["token_times_us"]
        delta=[b-a for a,b in zip(stamp,stamp[1:])]
        gap=percentile(delta)
        if (min(delta)<0 or stamp[0]<t or gap!=record["server_itl_p95_us"]
                or not route["input_tokens"]==record["input_tokens"]==row["prompt_tokens"]):
            raise ValueError("wrong time or input length")
        result[rid]=dict(input=record["input_tokens"],replica=route["replica"],
                         prior_second=bisect_left(ticks,t)-bisect_left(ticks,t-1_000_000),
                         first_us=stamp[0]-t, gap_us=gap, last_us=stamp[-1]-t,
                         delivered=record["status"]=="success")
    return result


def read(run):
    root=RUNS/run/"assembled"
    score=json.loads((root/"score.json").read_bytes())
    requests=index(load(root/"per-request.jsonl"))
    if (score["client_run_id"]!=run or not score["matched_engine"] or not score["send_valid"]
            or len(requests)!=score["planned"]):
        raise ValueError("unverified score")
    full=cohort(requests,index(load(root/"routes.jsonl")),index(load(root/"tokens.jsonl")))
    if sum(t["delivered"] for t in full.values())!=score["success"]:
        raise ValueError("driver success count differs")
    return score["manifest_sha256"],requests.keys(),full


def paired(control, candidate):
    digest,plan,a=control
    sha,other,b=candidate
    if (digest,plan)!=(sha,other):
        raise ValueError("different planned cohorts")
    both=sorted(a.keys() & b.keys())
    if any(a[k]["input"]!=b[k]["input"] for k in both):
        raise ValueError("input length changed")
    result=dict(planned=len(plan),engine_A=len(a),engine_B=len(b),engine_both=len(both),
                wsl_both=sum(a[k]["delivered"] and b[k]["delivered"] for k in both))
    for field in ("prior_second","first_us","gap_us","last_us"):
        for key,side in [("A",a),("B",b)]:
            result[f"{field}_{key}_p95"]=percentile([side[k][field] for k in both])
        changes=[b[k][field]-a[k][field] for k in both]
        result[f"{field}_median_delta"]=median(changes) if changes else None
        result[f"{field}_lower"]=sum(x<0 for x in changes)
    details=[dict(request_id=k,**{f"{col}_{tag}":value for tag,side in [("A",a),("B",b)]
                                     for col,value in side[k].items()}) for k in both]
    return result,details


def emit(file, rows, header):
    with (REPORT/file).open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else header,lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def main():
    digest=hashlib.sha256((RUNS/"frozen-01/contract.json").read_bytes()).hexdigest()
    slots={}
    with (REPORT/"frozen-schedule.csv").open(encoding="utf-8-sig") as f:
        for x in csv.DictReader(f):
            if (x["contract_sha256"]==digest and x["status"]=="selected"
                    and x["profile"]=="steady-decode" and x["variant"] in ("A1","A2","B")):
                key=x["phase"],int(x["round"]),x["offered_rps"],x["manifest_sha256"]
                group=slots.setdefault(key,{})
                if x["variant"] in group:
                    raise ValueError("duplicate formal slot")
                group[x["variant"]]=x["selected_run_id"]
    rows,details=[],[]
    for (phase,rnd,rate,sha),group in sorted(slots.items(),key=lambda t: (float(t[0][2]),t[0][1])):
        if "B" not in group:
            continue
        candidate=read(group["B"])
        if candidate[0]!=sha:
            raise ValueError("wrong schedule digest")
        for name in ("A1","A2"):
            if name not in group:
                continue
            head=dict(phase=phase,round=rnd,rps=rate,control=name,parent=group[name],candidate=group["B"])
            values,pairs=paired(read(group[name]),candidate)
            rows.append({**head,**values})
            details.extend({**head,**p} for p in pairs)
    emit("engine-pairs.csv",rows,["phase","round","parent","candidate"])
    emit("engine-pair-requests.csv",details,["phase","round","parent","candidate","request_id"])
    lines=["# 如果服务器算完了，WSL 却没收全", "",
        "这项事后诊断只取同轮同一清单、两边都正常生成 256 个 token 的同编号请求。把客户端没有收全的请求也纳入引擎分析，可以检查只看完整返回是否遗漏了大量计算。所有正式成绩仍按 [WSL 全计划分母](acceptance.md) 计算。", "",
        "每个单元格中左边是对手，右边是六加二。首字和完成从网关选组算到引擎提交第一和最后一个 token，均用服务器时钟。流内取 255 个真实 token 间隔的 P95，再跨请求取 P95。前一秒入场数统计每条请求选组前一秒内全机的选组次数，含预热，表中展示其 P95。","","| 每秒计划 / 轮次 | 对手 → 六加二 | 计划 | 双方 WSL 收全 | 双方引擎完成 | 前一秒入场 | 首字 P95 秒 | 间隔 P95 ms | 完成 P95 秒 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        def show(field,scale,places):
            if not r["engine_both"]:
                return "缺测"
            return " → ".join(f"{r[f'{field}_{side}_p95']/scale:.{places}f}" for side in ("A","B"))
        lines.append(f"| {float(r['rps']):g} / R{r['round']} | [{r['control']}](../runs/{r['parent']}/assembled/score.json) → "
                     f"[B](../runs/{r['candidate']}/assembled/score.json) | {r['planned']} | {r['wsl_both']} | {r['engine_both']} | "
                     f"{show('prior_second',1,0)} | {show('first_us',1e6,2)} | {show('gap_us',1e3,2)} | {show('last_us',1e6,2)} |")
    lines+=["","网关选组发生前的阻塞没有计入服务时间。网络可能把请求压成不同大小的批次，同一编号在两边遇到的并发和队列也会不同。这里能核对计算发生在哪一段，无法据此断定布局加速的幅度。另见[实际入场](实际入场.md)和[固定网关放行节奏的对照](分流与链路.md)。","",
            "[逐条记录](engine-pair-requests.csv) · [完整配对统计](engine-pairs.csv) · [只看双方收全的比较](paired-deliveries.csv)。复算使用 `python analysis/engine_pairs.py`。"]
    (REPORT/"引擎配对.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(len(rows),"comparisons",len(details),"paired engine completions")


if __name__=="__main__":
    main()
