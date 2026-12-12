"""Recover only the observable fields of a broken four-wave development comparison."""
import csv
import hashlib
import json
from pathlib import Path

import admission_effect as a


def inspect_wave(folder, policy, plan, events):
    start, left = a.boundary(folder, "before", policy)
    stop, right = a.boundary(folder, "after", policy)
    clients = a.index(a.load(folder/"staged-responses.jsonl"))
    log = a.load(folder/"routes.jsonl")
    routes = a.index([x for x in log if x["event"] == "route"])
    ends = a.index([x for x in log if x["event"] == "end"])
    toks = a.index([x for x in events if start <= x["server_end_us"] <= stop])
    if not (list(routes) == list(plan) and clients.keys() == ends.keys() == toks.keys() == plan.keys()):
        raise ValueError("server diagnostic lacks one complete trace per planned arrival")
    offsets = {r["target_us"]-plan[k]["arrival_offset_us"] for k,r in routes.items()}
    late = [r["server_us"]-r["target_us"] for r in routes.values()]
    if (len(offsets)!=1 or min(late)<0 or max(late)>20000 or
            min(x["staged_us"] for x in routes.values()) < start or
            max(x["staged_us"] for x in routes.values()) + 2000000 > min(offsets)):
        raise ValueError("invalid release clock")
    if left == right:
        rows, summary, _ = a.controlled(folder,plan,events,policy)
    else:
        # Only server-side observations survive. WSL TTFT here includes artificial staging.
        local = {rid:dict(status=x["status"],passes=False,ttft_us=None,client_chunk_p95_us=None)
                 for rid,x in clients.items()}
        rows = a.request_metrics(plan,routes,toks,local)
        for row in rows.values():
            for key in ("wsl_pass","wsl_gap_p95_us","outside_first_us"):
                row.pop(key)
        summary = a.summarize(rows,routes)
    if any(not row["server_complete"] for row in rows.values()):
        raise ValueError("incomplete final server tokens")
    summary.update(id=folder.name,unchanged=left==right,max_late_us=max(late),
                   status200=sum(x.get("upstream_status")==200 for x in ends.values()))
    return rows,summary,left,right


def main():
    out = a.ROOT/"report"
    plan = a.index(a.load(a.MANIFEST))
    prefix = "S1-paced-diagnostic-01"
    if (hashlib.sha256(a.MANIFEST.read_bytes()).hexdigest()!=a.SHA or len(plan)!=96
            or (a.RUNS/prefix/"manifest.sha256").read_text().strip()!=a.SHA):
        raise ValueError("wrong validation arrivals")
    events = [event for group in ("ep6","pp2") for p in (a.RUNS/f"{prefix}-{group}").glob("tokens-*.jsonl")
              for event in a.rows_from(p) if event["request_id"] in plan]
    result = [inspect_wave(a.RUNS/f"{prefix}-g{i}-{p}",p,plan,events) for i,p in enumerate(a.POLICIES,1)]
    if result[0][2] == result[0][3] or len({identity for item in result[1:] for identity in item[2:]})!=1:
        raise ValueError("this report is for the interrupted first wave and the three intact waves")
    table = []
    keys = ("request_id","replica","server_complete","route_to_first_us","itl_p95_us",
            "internal_ok","wsl_complete","gate_gap_p95_us","wsl_gap_p95_us")
    with (out/"paced-observations.csv").open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=["run_id",*keys],lineterminator="\n")
        writer.writeheader()
        for i,(rows,s,_,__) in enumerate(result,1):
            for row in rows.values():
                writer.writerow(dict(run_id=s["id"],**{k:row.get(k) for k in keys}))
            gap = s.get("p95_wsl_gap_p95_us")
            wsl = f"{gap/1000:.2f}" if gap is not None else "缺失"
            label = "静态" if i in (1,4) else "积压"
            table.append(f"| [{i} {label}](../runs/{s['id']}/routes.jsonl) | {s['max_late_us']/1000:.3f} | "
                         f"{s['server_complete']}/96 | {s['wsl_complete']}/96 | {s['internal_ok']}/96 | "
                         f"{s['p95_route_to_first_us']/1000:.2f} | {s['p95_itl_p95_us']/1000:.2f} | {wsl} |")
    changes = a.compare(result[3][0],result[2][0],"internal_ok")["all"]
    lines = [
        "# 分流收益和本机回程能分开看吗", "",
        "这组四轮对照未通过事前规定的完整性检查。第一轮 SSH 隧道重启，网关记录了全部 96 条结束，引擎也完成了 96 条，"
        "但 WSL 仅收全 75 条。无法按原计划确认两对都复现。以下保留四轮服务器观测，后两轮只作单对诊断。", "",
        "WSL 先提交所有请求。网关收到 96 条并核对哈希后按同一时间表放行，四轮放行跨度均约 42.61 秒。"
        "服务器首字从选组算到首 token。内部合格条数要求在计划长度结束、短输入首字不超过 2 秒或长输入不超过 8 秒，"
        "且请求内真实 token 间隔 P95 不超过 100 毫秒。这里的间隔列先按请求取 P95，再对各请求取 P95。", "",
        "| 顺序 | 放行最大偏差 ms | 引擎完成 | WSL 收全 | 内部合格 | 服务器首字 P95 ms | 服务器间隔 ms | WSL 间隔 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|", *table, "",
        f"第三、四轮使用同一个隧道进程，均通过逐条字节、终态与排空检查。相同的 96 条请求从静态改为按积压分流，"
        f"有 {changes['gained']} 条从内部失守变成合格，{changes['lost']} 条发生反向变化。"
        "这一对说明在相近入场节奏下，服务端仍能观察到改善。回程背压和单次波动尚未排除。", "",
        "第二、三轮使用同一种分流策略，服务器间隔接近，WSL 的可见间隔却有明显差距。主动等待放行的时间不计为正式首字。"
        "整组不参与容量、正式通过率或候选重选。", "",
        "[事前规则](../runs/S1-paced-protocol/设计.md) · [逐条观测](paced-observations.csv) · "
        "[首轮隧道起点](../runs/S1-paced-diagnostic-01-g1-static/tunnel-before.json) · "
        "[首轮隧道终点](../runs/S1-paced-diagnostic-01-g1-static/tunnel-after.json)", "",
        "在项目根目录运行 `python analysis/arrival_audit.py` 可离线复算。"]
    (out/"分流与链路.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(changes)
    print("\n".join(table))


if __name__=="__main__":
    main()
