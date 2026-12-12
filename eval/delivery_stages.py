"""Reconcile engine, gateway pre-write and WSL timings for completed fixed-length runs."""
import argparse
from array import array
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys

from gateway_delivery import LIMIT_US, classification, gateway_times
from score import index, load, percentile, rows_from

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"analysis"))
from admission_effect import gap, request_metrics
from link_impact import run_folder

STAGES=("engine","gateway","wsl")
PAIRS=(("engine","gateway"),("gateway","wsl"),("engine","wsl"))
TYPES=("pass","ttft","gap","both","missing")
QUADS=("both_within_100ms","wsl_only_over_100ms","gateway_only_over_100ms","both_over_100ms")


def classify(row,stage,first=None,tail=None,reason=None):
    if (first is not None and first<0) or (tail is not None and tail<0):
        raise ValueError(f"negative interval at {stage}: {row['request_id']}")
    if not reason and (first is None or tail is None):
        reason="insufficient_timestamps"
    if reason:
        result="missing"
    else:
        result=TYPES[int(first>row["limit_us"])+2*int(tail>LIMIT_US)]
    row.update({stage:result,stage+"_first_us":first,stage+"_gap_p95_us":tail,stage+"_missing":reason})


def read_run(name):
    base=ROOT/"runs"/name
    if Path(name).name!=name or name in (".","..") or name.endswith("-quality"):
        raise ValueError(f"expected a performance run ID: {name}")
    folder=next((base/d for d in ("assembled","engine") if (base/d/"score.json").exists()),None)
    if not folder:
        raise ValueError(f"no assembled performance score for {name}")
    score=json.loads((folder/"score.json").read_bytes())
    args=json.loads((folder/"assemble-command.json").read_bytes())
    manifest,replay,gateway=(run_folder(ROOT,args[i]) for i in (1,2,args.index("--gateway-log")+1))
    meta=json.loads((replay/"client-meta.json").read_bytes())
    if (score["client_run_id"]!=name or not replay.is_relative_to(base) or
            score["manifest_sha256"]!=meta["manifest_sha256"] or score["workload"]=="quality"):
        raise ValueError(f"mismatched run or manifest in {folder}")
    digest=hashlib.sha256()
    with manifest.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            digest.update(block)
    if digest.hexdigest()!=score["manifest_sha256"]:
        raise ValueError(f"input changed: {name}")
    start=round(score["window_start_s"]*1e6)
    stop=start+round(score["window_duration_s"]*1e6)
    plan=index([{k:m[k] for k in ("request_id","input_tokens","max_tokens","arrival_offset_us","ignore_eos")}
                for m in rows_from(manifest) if start<=m["arrival_offset_us"]<stop])
    scored=index(load(folder/"per-request.jsonl"))
    if (not plan or plan.keys()!=scored.keys() or len(plan)!=score["planned"]
            or sum(r["status"]=="success" for r in scored.values())!=score["success"]
            or any(not p["ignore_eos"] for p in plan.values())):
        raise ValueError(f"need fixed-length output and identical measured request sets: {name}")
    routes=index([{k:r[k] for k in ("request_id","replica","server_us","input_tokens")}
                  for r in rows_from(folder/"routes.jsonl") if r["request_id"] in plan])
    rows={}
    for rid,p in plan.items():
        s=scored[rid]
        if s["planned_us"]!=meta["origin_us"]+p["arrival_offset_us"] or s["input_tokens"]!=p["input_tokens"]:
            raise ValueError(f"wrong input or planned time: {rid}")
        row=rows[rid]=dict(request_id=rid,replica=routes.get(rid,{}).get("replica"),
                           limit_us=2_000_000 if p["input_tokens"]<=2048 else 8_000_000)
        classify(row,"engine",reason="no_terminal" if rid in routes else "no_route")
        for stage in ("gateway","wsl"):
            classify(row,stage,reason="no_client")
    seen=set()
    for token in rows_from(folder/"tokens.jsonl"):
        rid=token["request_id"]
        if rid not in plan:
            continue
        if rid in seen:
            raise ValueError(f"duplicate engine record: {rid}")
        seen.add(rid)
        m=request_metrics({rid:plan[rid]},routes,{rid:token},scored)[rid]
        tail=gap(token["token_times_us"])
        classify(rows[rid],"engine",m["route_to_first_us"],tail,None if m["server_complete"] else "incomplete_engine")
        if m["internal_ok"]!=(rows[rid]["engine"]=="pass") or tail!=scored[rid]["server_itl_p95_us"]:
            raise ValueError(f"engine score mismatch: {rid}")

    # Retain just two packed integers per non-empty SSE block, never the response text.
    traces={}
    seen.clear()
    for c in rows_from(replay/"client.jsonl"):
        rid=c["request_id"]
        if rid not in plan:
            continue
        row,s=rows[rid],scored[rid]
        if rid in seen or c["status"]!=s["status"] or c["scheduled_us"]!=s["planned_us"]:
            raise ValueError(f"client mismatch: {rid}")
        seen.add(rid)
        blocks=c.get("chunks",[])
        times=[b["at_us"] for b in blocks]
        first=times[0]-c["send_us"] if times and c.get("send_us") is not None else None
        tail=gap(times)
        reason="incomplete_stream" if c["status"]!="success" else "fewer_than_two_blocks" if len(times)<2 else None
        classify(row,"wsl",first,tail,reason)
        if first!=s["ttft_us"] or tail!=s["client_chunk_p95_us"] or (row["wsl"]=="pass")!=s["passes"]:
            raise ValueError(f"WSL score mismatch: {rid}")
        if reason or not c.get("stream_id") or rid not in routes:
            classify(row,"gateway",reason=reason or ("no_route" if rid not in routes else "untraced"))
            continue
        row.update(stream_id=c["stream_id"],blocks=len(blocks))
        traces[rid]=(c["done_end_byte"],array("Q",times),array("Q",(b["end_byte"] for b in blocks)))
        classify(row,"gateway",reason="missing_gateway_end")
    if any(scored[k]["status"]!="missing" for k in plan.keys()-seen):
        raise ValueError(f"missing client record: {name}")
    for end in rows_from(gateway):
        if end["event"]!="end" or not end.get("stream_id"):
            continue
        rid=end["request_id"]
        row=rows.get(rid)
        if not row or end["stream_id"]!=row.get("stream_id"):
            continue
        if rid not in traces or end["replica"]!=row["replica"] or end["upstream_status"]!=200:
            raise ValueError(f"gateway response mismatch: {rid}")
        done,times,offsets=traces.pop(rid)
        stamps=gateway_times(end,dict(request_id=rid,done_end_byte=done,
                             chunks=[dict(at_us=t,end_byte=b) for t,b in zip(times,offsets)]))
        if stamps is None:
            classify(row,"gateway",reason="byte_length_mismatch")
            continue
        classify(row,"gateway",stamps[0]-routes[rid]["server_us"],gap(stamps))
        row["first_end_byte"]=offsets[0]
    return summarize(name,folder,score,list(rows.values())),rows


def summarize(name,folder,score,rows):
    result=dict(run_id=name,manifest_sha256=score["manifest_sha256"],planned=len(rows),success=score["success"],
                window_duration_s=score["window_duration_s"],planned_per_s=len(rows)/score["window_duration_s"],
                send_valid=score["send_valid"],matched_engine=score["matched_engine"],
                source=(folder/"score.json").relative_to(ROOT).as_posix())
    for stage in STAGES:
        counts=Counter(r[stage] for r in rows)
        result.update({stage+"_"+k:counts[k] for k in TYPES})
        missing=Counter(r[stage+"_missing"] for r in rows if r[stage]=="missing")
        result[stage+"_reasons"]=json.dumps(missing,sort_keys=True)
        for metric in ("first_us","gap_p95_us"):
            result[stage+"_p95_"+metric]=percentile([r[stage+"_"+metric] for r in rows if r[stage]!="missing"])
    for a,b in PAIRS:
        key=a+"_to_"+b+"_"
        valid=[r for r in rows if "missing" not in (r[a],r[b])]
        lost=Counter(r[b] for r in valid if r[a]=="pass" and r[b]!="pass")
        result[key+"paired"]=len(valid)
        result[key+"unpaired"]=len(rows)-len(valid)
        result[key+"lost"]=sum(lost.values())
        result[key+"gained"]=sum(r[a]!="pass" and r[b]=="pass" for r in valid)
        result[key+"net"]=result[key+"gained"]-result[key+"lost"]
        result.update({key+"lost_"+s:lost[s] for s in ("ttft","gap","both")})
    quads=Counter(classification(r["gateway_gap_p95_us"],r["wsl_gap_p95_us"])
                  for r in rows if "missing" not in (r["gateway"],r["wsl"]))
    result.update({key:quads[key] for key in QUADS})
    check=folder/"gateway-delivery.json"
    if check.exists():
        delivery=json.loads(check.read_bytes())
        if (any(delivery[k]!=result[k] for k in (*QUADS,"manifest_sha256","planned"))
                or delivery["client_run_id"]!=name or delivery["paired"]!=sum(quads.values())):
            raise ValueError(f"paired-block check failed: {name}")
    if result["wsl_pass"]!=score["passes"]:
        raise ValueError(f"WSL total differs: {name}")
    return result


def examples(rows):
    # First planned request in each of five timing patterns. No cherry-picking of extrema.
    for a,b,source,target in (("engine","gateway","pass","gap"),
                              *(("gateway","wsl","pass",k) for k in ("gap","ttft","both")),
                              ("gateway","wsl","gap","pass")):
        r=next((x for x in rows.values() if x[a]==source and x[b]==target),None)
        if r:
            yield r


def markdown(results,samples,command,out=None):
    out=(out or ROOT/"report").resolve()
    labels={"engine":"引擎","gateway":"网关","wsl":"WSL"}
    def ms(t):
        return "—" if t is None else f"{t/1000:.3f}"
    lines=["# 从引擎提交到本机看到内容",""]
    by_id={r["run_id"]:r for r in results}
    a,s=(by_id.get(k+"-fd-raw-r7p5-pressure-01") for k in ("A2","S1"))
    if a and s and a["manifest_sha256"]==s["manifest_sha256"] and not s["gateway_ttft"] and all(
            x["send_valid"] and x["matched_engine"] and all(x[k+"_missing"]==0 for k in STAGES) for x in (a,s)):
        lines.extend([f"A2 和 S1 以每秒 7.5 条回放同一份清单，各有 {s['planned']} 条计分到达。"
                      f"引擎侧分别有 {a['engine_pass']} 和 {s['engine_pass']} 条达标，"
                      f"WSL 侧分别有 {a['wsl_pass']} 和 {s['wsl_pass']} 条达标。"
                      f"按 S1 减 A2 计算，达标数之差在引擎、网关、WSL 三处依次为 "
                      f"**{s['engine_pass']-a['engine_pass']:+d}、{s['gateway_pass']-a['gateway_pass']:+d}、"
                      f"{s['wsl_pass']-a['wsl_pass']:+d}**。端到端成绩以 WSL 为准。","",
                      f"S1 有 {s['gateway_pass']} 条在网关写出前达标，转到 WSL 口径后失去 {s['gateway_to_wsl_lost']} 条，"
                      f"另有 {s['gateway_to_wsl_gained']} 条转为达标。"
                      f"只比较同一批内容块之间的间隔，网关合格而 WSL 超限的 {s['wsl_only_over_100ms']} 条中，"
                      f"{s['gateway_to_wsl_lost_gap']} 条只超间隔，{s['gateway_to_wsl_lost_both']} 条还超首字。"
                      f"仅首字超限的 {s['gateway_to_wsl_lost_ttft']} 条不在这项间隔统计里。",""])
    lines.extend(["## 每个计时点的结果","",
                  "分母包含全部计分到达。各行的达标、仅首字超限、仅间隔超限、两项超限与缺失合计为分母。"
                  "缺失包括未完成、终态缺失、无法配对或不足两个内容块，计入分母且不给达标。"
                  "整行都缺少计时记录时用横线表示无法判断，不能解释为全部超时。"
                  "两个 P95 均限该行有完整时序的请求，间隔先在各请求内取 P95，再跨请求取 P95。","",
                  "| 运行 | 计时点 | 分母 | 达标 | 仅首字 | 仅间隔 | 两项 | 缺失 | 首字 P95 ms | 间隔 P95 的 P95 ms |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in results:
        tag="" if r["send_valid"] and r["matched_engine"] else "（发压或引擎匹配异常）"
        for stage in STAGES:
            prefix=stage+"_"
            values=" | ".join(str(r[prefix+k]) for k in TYPES)
            if r[prefix+"missing"]==r["planned"]:
                values=" | ".join(str(r["planned"]) if k=="missing" else "—" for k in TYPES)
            source=Path(os.path.relpath(ROOT/r["source"],out)).as_posix()
            lines.append(f"| [{r['run_id']}]({source}){tag} | {labels[stage]} | {r['planned']} | {values} | "
                         f"{ms(r[prefix+'p95_first_us'])} | {ms(r[prefix+'p95_gap_p95_us'])} |")
    lines.extend(["","## 同一请求在哪一步改变结果","",
                  "只对两侧都有完整时序的请求计得失。从达标变为未达标记为失去，反向记为新增。"
                  "缺失的原因与仅按间隔判断的四种组合见 [CSV](delivery-stages.csv)。","",
                  "| 运行 | 比较 | 可配对 | 失去 | 新增 | 净增 | 失去中仅首字 | 仅间隔 | 两项 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for r in results:
        for left,right in PAIRS:
            k=left+"_to_"+right+"_"
            lost,gained=r[k+"lost"],r[k+"gained"]
            lines.append(f"| {r['run_id']} | {labels[left]} → {labels[right]} | {r[k+'paired']} | {lost} | "
                         f"{gained} | {gained-lost:+d} | {r[k+'lost_ttft']} | {r[k+'lost_gap']} | {r[k+'lost_both']} |")
    lines.extend(["","## 计时边界","",
                  "- 引擎从网关选组计到第一枚真实提交的 token，用相邻 token 的实际提交间隔。要求按计划长度完成。",
                  "- 网关从同一选组事件计到首个非空内容块末字节所在的写操作。时间戳在调用写操作之前采集。"
                  "按请求 ID、响应 ID 和每个块的末字节位置配对 WSL，核对整段字节数。一次写入可包含多块，也可能只含半块。",
                  "- WSL 从本机发出请求头计到读出第一块有效内容。首字门槛为输入不超过 2048 token 时 2 秒，"
                  "更长输入 8 秒。三处均以请求内 P95 间隔不超过 100 ms 为准。",
                  "- 引擎提交与可见内容块未必一一对应。WSL 首字还包括请求去程及网关选组前的处理。"
                  "同块间隔差涉及网关写回、隧道、网络、缓冲和本机读取调度。各时间差只在同一主机内计算，"
                  "不能据此量出单向网络时延或单独归因给 WSL。","",
                  "## 逐条复核","",
                  "每轮按计划顺序选取引擎达标后网关间隔超限、网关达标后 WSL 三类失分、网关间隔超限后 WSL 达标的首个例子。"
                  "每个计时点的两列数字为首字耗时和请求内 P95 间隔，单位 ms。","",
                  "| 运行 | 请求 ID | 副本 | 引擎 | 网关 | WSL |",
                  "|---|---|---|---:|---:|---:|"])
    for name,examples_for_run in samples.items():
        for r in examples_for_run:
            values=" | ".join(f"{ms(r[k+'_first_us'])} / {ms(r[k+'_gap_p95_us'])}" for k in STAGES)
            lines.append(f"| {name} | {r['request_id']} | {r['replica']} | {values} |")
    lines.extend(["","从包根目录执行。带 `--request` 时只打印对应的逐条 JSON，包含微秒时间差、响应 ID 和首块末字节位置。"
                  "传入 `--all` 时仅扫描总表中已有独立网关配对文件的已归档性能轮次，未按正式入选状态过滤。","",
                  "```bash","python -B eval/delivery_stages.py "+command])
    for name,records in samples.items():
        if records:
            lines.append("python -B eval/delivery_stages.py "+shlex.join([name,*[z for r in records[:3]
                         for z in ("--request",r["request_id"])]]))
    return "\n".join(lines+["```",""])


def indexed(formal=False):
    with (ROOT/"report/overall.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if formal and (not row["phase"] or row["selected"]!="True"):
                continue
            d=(ROOT/row["source"]).parent
            if d.name in ("assembled","engine") and all((d/k).is_file() for k in
                    ("gateway-delivery.json","assemble-command.json","score.json")):
                yield row["run_id"]
            elif formal:
                raise ValueError(f"selected run without delivery evidence: {row['run_id']}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="*")
    p.add_argument("--all",action="store_true",help="include indexed performance runs with paired byte traces")
    p.add_argument("--formal",action="store_true",help="only the selected, frozen performance runs")
    p.add_argument("--request",action="append",help="print this request in each named run, without writing reports")
    p.add_argument("--out",type=Path,default=ROOT/"report")
    args=p.parse_args()
    if sum((bool(args.runs),args.all,args.formal))!=1 or (args.all or args.formal) and args.request:
        p.error("give explicit IDs, --formal or --all. --request requires explicit IDs")
    results,samples=[],{}
    for name in dict.fromkeys(indexed(args.formal) if args.all or args.formal else args.runs):
        summary,rows=read_run(name)
        if args.request:
            for rid in args.request:
                if rid not in rows:
                    p.error(f"{rid} outside the measured arrivals in {name}")
                print(json.dumps(dict(run_id=name,**rows[rid])))
        else:
            results.append(summary)
            samples[name]=list(examples(rows))
            print(name,summary["planned"],*(summary[k+"_pass"] for k in STAGES))
        del rows
    if not args.request:
        if not results:
            p.error("no completed performance run with matching byte traces")
        args.out.mkdir(parents=True,exist_ok=True)
        with (args.out/"delivery-stages.csv").open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)
        options="--formal" if args.formal else "--all" if args.all else shlex.join(args.runs)
        if args.out.resolve()!=ROOT/"report":
            options+=" --out "+shlex.quote(Path(os.path.relpath(args.out.resolve(),ROOT)).as_posix())
        (args.out/"delivery-stages.md").write_text(markdown(results,samples,options,args.out),encoding="utf-8")
