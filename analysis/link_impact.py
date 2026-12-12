"""Observe per-run request timing by the connection state recorded in the WSL HTTP client."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import math

ROOT=Path(__file__).resolve().parents[1]
GROUPS=("new","reused","unmarked")


def read(path):
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def keyed(items):
    data={}
    for row in items:
        rid=row["request_id"]
        if rid in data:
            raise ValueError(f"duplicate event for {rid}")
        data[rid]=row
    return data


def run_folder(root,arg):
    # Commands in a WSL recording can have an absolute /mnt/... prefix.
    parts=Path(arg).parts
    folder=(root/Path(*parts[parts.index("runs"):])).resolve()
    if not folder.is_relative_to(root/"runs"):
        raise ValueError(f"path outside the run archive: {arg}")
    return folder


def replay_folder(root,folder,rid):
    for name in ("assemble-command.json","join-command.json","interruption-command.json"):
        path=folder/name
        if path.exists():
            args=json.loads(path.read_bytes())
            if name=="interruption-command.json":
                return run_folder(root,args[1])/"replay"
            return run_folder(root,args[2])
    if (folder/"client-meta.json").is_file():
        return folder
    run=root/"runs"/rid
    return next(p for p in (run/"measure/replay",run/"replay",run) if (p/"client-meta.json").is_file())


def group_stats(items):
    total=len(items)
    failures=Counter(x["status"] for x in items if x["status"]!="success")
    http=Counter(x["http_status"] for x in items if (x["http_status"] or 0)>=400)
    result=dict(planned=total,success=total-sum(failures.values()),failures=sum(failures.values()),
                passes=sum(x["passes"] for x in items),failed_slo=total-sum(x["passes"] for x in items),
                timeout=failures["timeout"],missing=failures["missing"],
                http_errors=sum(http.values()),http_error_counts=json.dumps(dict(http),sort_keys=True),
                routed=sum(x["routed"] for x in items),engine_records=sum(x["engine"] for x in items),
                ttft_over_limit=sum(x["late_ttft"] for x in items),visible_p95_over_100ms=sum(x["late_gap"] for x in items))
    for metric in ("scheduled_offset_us","dispatch_to_headers_us","input_tokens","active_at_route","pending_at_route",
                   "wsl_ttft_us","visible_request_p95_us","route_to_first_token_us","engine_request_p95_itl_us",
                   "successful_wsl_ttft_us","successful_visible_request_p95_us","successful_route_to_first_token_us"):
        values=sorted(x[metric] for x in items if x[metric] is not None)
        result["n_"+metric]=len(values)
        for q in (50,95):
            result[f"p{q}_"+metric]=values[math.ceil(len(values)*q/100)-1] if values else None
    return result


def summarize(root,row):
    rid=row["run_id"]
    folder=(root/row["source"]).parent
    replay=replay_folder(root,folder,rid)
    score=json.loads((root/row["source"]).read_bytes())
    meta=json.loads((replay/"client-meta.json").read_bytes())
    if (score.get("manifest_sha256",meta["manifest_sha256"])!=meta["manifest_sha256"] or
            score.get("client_run_id",rid)!=rid or score["planned"]!=int(row["planned"])):
        raise ValueError(f"different inputs or score identities: {rid}")
    details=next(folder/n for n in ("per-request.jsonl","request-scores.jsonl") if (folder/n).is_file())
    measured=keyed(read(details))
    clients={}
    for c in read(replay/"client.jsonl"):
        key=c["request_id"]
        if key not in measured:
            continue
        if (key in clients or measured[key]["planned_us"]!=c["scheduled_us"] or
                measured[key]["status"]!=c["status"]):
            raise ValueError(f"WSL identity mismatch in {rid}/{key}")
        clients[key]={name:c.get(name) for name in ("connection","http_status","dispatch_us","send_us")}
    route_log=(folder/"routes.jsonl").is_file()
    token_log=(folder/"tokens.jsonl").is_file()
    routes=keyed(r for r in read(folder/"routes.jsonl") if r["request_id"] in measured) if route_log else {}
    tokens=keyed(dict(request_id=t["request_id"],first=next(iter(t["token_times_us"]),None))
                 for t in read(folder/"tokens.jsonl") if t["request_id"] in measured) if token_log else {}
    origin=meta["origin_us"]+round(score.get("window_start_s",0)*1e6)
    groups=defaultdict(list)
    for key,d in measured.items():
        c=clients.get(key,{})
        if not c and d["status"]!="missing":
            raise ValueError(f"no raw WSL record for {rid}/{key}")
        conn=c.get("connection") or "unmarked"
        if conn not in GROUPS:
            raise ValueError(f"unexpected connection marker: {conn}")
        length="1-2048" if d["input_tokens"]<=2048 else "2049+"
        route=routes.get(key)
        selected=next((g for g in route.get("snapshot",[]) if g["name"]==route["replica"]),{}) if route else {}
        first=tokens.get(key,{}).get("first")
        server=first-route["server_us"] if route and first is not None else None
        pre=c["send_us"]-c["dispatch_us"] if c.get("send_us") is not None else None
        if (server is not None and server<0) or (pre is not None and pre<0):
            raise ValueError(f"negative single-clock duration in {rid}/{key}")
        ok=d["status"]=="success"
        ttft,gap=d["ttft_us"],d["client_chunk_p95_us"]
        groups[length,conn].append(dict(status=d["status"],http_status=c.get("http_status"),passes=d["passes"],
            input_tokens=d["input_tokens"],scheduled_offset_us=d["planned_us"]-origin,dispatch_to_headers_us=pre,
            active_at_route=selected.get("active"),pending_at_route=selected.get("pending_requests"),
            routed=bool(route),engine=key in tokens,wsl_ttft_us=ttft,visible_request_p95_us=gap,
            late_ttft=ttft is not None and ttft>(2_000_000 if length=="1-2048" else 8_000_000),
            late_gap=gap is not None and gap>100_000,route_to_first_token_us=server,
            engine_request_p95_itl_us=d.get("server_itl_p95_us"),successful_wsl_ttft_us=ttft if ok else None,
            successful_visible_request_p95_us=gap if ok else None,successful_route_to_first_token_us=server if ok else None))
    identity={k:row.get(k) for k in ("run_id","workload","phase","profile","variant","round","offered_rps",
                                    "selected","send_valid","matched_engine")}
    rows=[dict(**identity,run_planned=score["planned"],input_bucket=length,connection=conn,**group_stats(items),
               gateway_log_available=route_log,engine_log_available=token_log,
               details=details.relative_to(root).as_posix(),client=(replay/"client.jsonl").relative_to(root).as_posix(),
               score=row["source"]) for (length,conn),items in sorted(groups.items())]
    for group in rows:
        if not route_log:
            group["routed"]=None
        if not token_log:
            group["engine_records"]=None
    for name in ("planned","success","passes"):
        if sum(x[name] for x in rows)!=int(row[name]) or int(row[name])!=score[name]:
            raise ValueError(f"connection groups do not reconcile with {rid}/{name}")
    return rows


def markdown(rows):
    total=Counter()
    cohorts=defaultdict(dict)
    for row in rows:
        total[row["connection"]]+=row["planned"]
        if row["send_valid"]=="True" and row["matched_engine"]=="True" and (not row["phase"] or row["selected"]=="True"):
            cohorts[row["run_id"],row["input_bucket"]][row["connection"]]=row
    pairs=[group for group in cohorts.values() if "new" in group and "reused" in group]
    pairs.sort(key=lambda g:(-min(g["new"]["planned"],g["reused"]["planned"]),g["new"]["run_id"]))
    text=["# WSL 连接复用与时延观测","",
          f'共核对 {len({r["run_id"] for r in rows}):,} 轮、{sum(total.values()):,} 条计分到达。'
          f'其中新建连接 {total["new"]:,} 条，复用连接 {total["reused"]:,} 条，未标记 {total["unmarked"]:,} 条。'
          '每轮按计分请求 ID 和计划时间匹配原始 WSL 记录，剔除预热后与原分数核对到达数、完整响应数和达标数。',
          "","## 同轮同输入档对照","",
          f'在发压有效且匹配引擎记录的测量中，{len(pairs)} 个运行与输入长度组合同时出现新建和复用。'
          '正式轮仅列入已选中的有效尝试。下表按两组中较小的样本量从高到低列出前 12 个组合，每格顺序均为新建 / 复用。'
          '时延取已观测值的 P95，单位为毫秒。未观测值用空线标记。',
          "","| 运行 | 输入 token | 到达 | 未完整返回 | WSL 首字 | 可见间隔 | 选组至首 token | 选组时活跃流 |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for pair in pairs[:12]:
        def cell(key,scale=1):
            values=[pair[k][key] for k in ("new","reused")]
            return " / ".join("—" if x is None else f"{x/scale:.1f}" if scale!=1 else str(x) for x in values)
        r=pair["new"]
        text.append(f'| `{r["run_id"]}` | {r["input_bucket"]} | {cell("planned")} | {cell("failures")} | '
                    f'{cell("p95_wsl_ttft_us",1000)} | {cell("p95_visible_request_p95_us",1000)} | '
                    f'{cell("p95_route_to_first_token_us",1000)} | {cell("p95_active_at_route")} |')
    examples=("A2-inject-short-01","A2-graph-raw-k256-pressure-01")
    if all({"new","reused"}<=cohorts.get((rid,"1-2048"),{}).keys() for rid in examples):
        text.extend(["","## 同一布局中方向相反的两次观测",""])
        for rid in examples:
            a,b=(cohorts[rid,"1-2048"][k] for k in ("new","reused"))
            text.append(f'[{rid}](../{a["score"]}) 的短输入中，新建 {a["planned"]} 条、复用 {b["planned"]} 条。'
                f'两组 WSL 首字 P95 分别是 {a["p95_wsl_ttft_us"]/1000:.1f} 和 {b["p95_wsl_ttft_us"]/1000:.1f} ms，'
                f'网关选组到首 token 的 P95 为 {a["p95_route_to_first_token_us"]/1000:.1f} 和 {b["p95_route_to_first_token_us"]/1000:.1f} ms。'
                f'两组计划到达时刻的中位数距计分开始分别为 {a["p50_scheduled_offset_us"]/1e6:.1f} 和 {b["p50_scheduled_offset_us"]/1e6:.1f} 秒。')
            text.append("")
    text.extend(["","## 读表方法","",
        "1. [完整分组表](connection-impact.csv)覆盖全部轮次及无效尝试。只列实际出现的分组。"
        "未标记包括较早版本未写连接状态的请求，也可能包含在连接回调前失败的请求。",
        "2. 连接状态来自 WSL aiohttp 的创建与复用回调，反映客户端连接池至本机转发端口的状态。"
        "新建连接不代表重新建立 SSH 隧道。WSL 首字从发出请求头到首个非空内容块，"
        "调度到请求头发出的时间另列为 `dispatch_to_headers_us`，其中还包含客户端排程。",
        "3. 网关选组到引擎首 token 只使用服务端时钟。可见间隔先在每条流内取 P95，再对这些请求取分位数。"
        "各指标的 `n_` 列给出可观测分母。时延包含有观测的未完成请求，另列 `successful_` 完整请求口径。"
        "`failures` 仅统计未完整返回，`failed_slo` 同时包含返回完整但时延超限的请求。",
        "4. 新建和复用由连接池在实际到达时选择。起始阶段、突发时刻、队列深度、所选副本和具体输入长度可能不同。"
        "用同组的计划到达偏移、输入长度、选组时活跃及待首字数量检查这些差异。两组 P95 的差无法单独估计建连成本或单程网络延时。",
        "","在项目根目录运行 `python analysis/link_impact.py` 可从当前总表及原始记录离线重建。",""])
    return "\n".join(text)


def build(root=ROOT):
    report=root/"report"
    with (report/"overall.csv").open(encoding="utf-8-sig",newline="") as f:
        runs=list(csv.DictReader(f))
    if len({r["run_id"] for r in runs})!=len(runs):
        raise ValueError("duplicate run in overall.csv")
    rows=[r for run in runs for r in summarize(root,run)]
    if not rows:
        raise ValueError("no measured arrivals available")
    with (report/"connection-impact.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (report/"connection-impact.md").write_text(markdown(rows),encoding="utf8")
    print(f"Verified connection groups for {len(runs)} runs and {sum(r['planned'] for r in rows)} arrivals")


if __name__=="__main__":
    build()
