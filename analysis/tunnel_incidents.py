"""Associate local SSH service events with WSL replays without changing their scores."""
import argparse
import csv
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
SERVICE = "moe-h24-stream-20261211.service"
CST = timezone(timedelta(hours=8))
ARCHIVE = ROOT / "runs/WSL-transport-events-01/events.json"


def clock(us):
    return datetime.fromtimestamp(us/1e6, CST).isoformat(timespec="milliseconds")


def classify(message):
    # Store a fixed vocabulary only. Never save service command lines or addresses.
    if "Broken pipe" in message:
        return "pipe"
    if "Timeout, server" in message:
        return "keepalive_timeout"
    if "Scheduled restart job" in message and "restart counter" in message:
        return "restart"
    if "Connection reset by peer" in message:
        return "reset"
    return None


def capture():
    h0 = json.loads((ROOT/"runs/project-clock.json").read_bytes())["h0"]
    # PowerShell records 100 ns fractions, Python 3.10 parses at most microseconds.
    stamp = re.sub(r"(\.\d{6})\d+",r"\1",h0)
    start = round(datetime.fromisoformat(stamp).timestamp()*1e6)
    end = time.time_ns()//1000
    raw = subprocess.check_output(
        ["journalctl","--user","--no-pager","-o","json","-u",SERVICE,
         "--since","@"+str(start//1_000_000)])
    events = []
    for row in map(json.loads, raw.splitlines()):
        us = int(row["__REALTIME_TIMESTAMP"])
        kind = classify(row.get("MESSAGE",""))
        if kind and start<=us<=end:
            events.append((us,kind))
    # If an old portion of the journal has been rotated, keep already captured entries.
    if ARCHIVE.is_file():
        old = json.loads(ARCHIVE.read_bytes())
        if old["unit"]!=SERVICE or old["start_us"]!=start or old["stop_us"]>end:
            raise ValueError("different journal or clock on resumption")
        events.extend((r["us"],r["kind"]) for r in old["events"])
    if not events:
        raise ValueError("no project tunnel events in this WSL journal")
    data = dict(unit=SERVICE,start_us=start,stop_us=end,events=[
        dict(us=us,local=clock(us),kind=k) for us,k in sorted(set(events))])
    ARCHIVE.parent.mkdir(exist_ok=True)
    tmp = ARCHIVE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n", encoding="utf8")
    tmp.replace(ARCHIVE)


def client_span(meta, rows, measured=None, stats=None):
    """Map WSL durations onto the local journal's clock only for event association."""
    offset = meta["wall_anchor_us"]-meta["mono_anchor_us"]
    first = last = None
    changes = Counter()
    failures = Counter()
    for r in rows:
        send = r.get("send_us") or r.get("dispatch_us")
        end = r.get("end_us")
        if send is None or end is None:
            continue
        if end<send:
            raise ValueError("request ended before it was sent")
        if stats is not None:
            changes[send]+=1
            changes[end]-=1
            if r["request_id"] in measured and r["status"]!="success":
                failures[(end+offset)//1_000_000]+=1
        first = send if first is None else min(first,send)
        last = end if last is None else max(last,end)
    if stats is not None:
        outstanding=peak=0
        for key in sorted(changes):
            outstanding+=changes[key]
            peak=max(peak,outstanding)
        second,count=min(failures.items(),key=lambda pair:(-pair[1],pair[0])) if failures else (None,0)
        stats.update(peak_unfinished_client=peak,peak_failures_one_second=count,
                     peak_failure_second=None if second is None else clock(second*1_000_000))
    return None if first is None else (first+offset,last+offset)


def associate(observation, journal):
    rid = observation["run_id"]
    folder = ROOT/"runs"/rid
    meta = next((folder/p for p in ("measure/replay/client-meta.json","replay/client-meta.json","client-meta.json")
                 if (folder/p).is_file()),None)
    if meta is None:
        return None
    rec = json.loads(meta.read_bytes())
    endpoint = urlparse(rec.get("endpoint",""))
    if endpoint.hostname!="127.0.0.1" or endpoint.port!=18000:
        return None  # private crossover tunnels carry their own logs
    if not observation["manifest_sha256"] and not observation.get("phase"):
        return None  # legacy smoke scores did not record the input digest
    if rec["manifest_sha256"]!=observation["manifest_sha256"]:
        raise ValueError(f"client and score use different arrivals for {rid}")
    score=(ROOT/observation["source"]).parent
    details=next((p for p in (score/"per-request.jsonl",score/"request-scores.jsonl") if p.exists()),None)
    stats={}
    ids=set()
    if details:
        with details.open("rb") as f:
            ids={row["request_id"] for row in map(json.loads,f)}
        if len(ids)!=int(observation["planned"]):
            raise ValueError(f"per-request coverage differs from plan for {rid}")
    with (meta.parent/"client.jsonl").open("rb") as stream:
        span = client_span(rec,map(json.loads,stream),ids,stats)
    if not details:
        stats.update(peak_failures_one_second=None,peak_failure_second=None)
    probes=meta.parent/"window-probes.jsonl"
    stats.update(time_probes=None,timestamped_probes=None)
    if probes.exists():
        with probes.open("rb") as f:
            outcomes=["server_us" in row for row in map(json.loads,f)]
        stats.update(time_probes=len(outcomes),timestamped_probes=sum(outcomes))
    if not span:
        return None
    start,end = span
    if not journal["start_us"]<=start<=end<=journal["stop_us"]:
        return None
    hits = [item for item in journal["events"] if start<=item["us"]<=end]
    planned = int(observation["planned"])
    success = int(observation["success"])
    return dict(run_id=rid, phase=observation.get("phase",""), variant=observation.get("variant",""),
                selected=observation.get("selected",""), start_local=clock(start),end_local=clock(end),
                planned=planned, success=success, missing=planned-success,
                affected=bool(hits),restarts=sum(x["kind"]=="restart" for x in hits),
                events=" | ".join(f"{item['local']} {item['kind']}" for item in hits),**stats,source=observation["source"])


def write_summary(rows):
    with (REPORT/"tunnel-incidents.csv").open("w",encoding="utf-8-sig",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# WSL 回放期间出现过哪些隧道异常","",
        "用每轮本机时钟锚点把第一次发送至最后一次结束映射到 WSL 系统日志，包含预热和排空前的请求。"
        "标记 SSH 连接断开、保活超时、连接重置与自动重启。计数只取原计分窗口的计划请求。"
        "时间重叠仅用于定位，无法判定哪台机器或哪段网络触发了中断。","",
        "所有原始成绩均保留。日志中未出现中断仍可能有网络抖动、内容合并或服务端故障。"
        "未记录输入摘要的早期试跑不列入。专用交叉试验另用自己的连接和日志。"
        "下表用于解释数据质量，不能用两行的差估计链路因果影响。","",
        "逐窗口表中的本机未结束峰值从请求发送（无发送事件时使用调度时刻）到客户端结束，含预热。"
        "失败最集中的一秒按计分请求的本机终态记录统计。探针计数只看回放期间，未计入压测前后校时。"
        "以上均不代表 GPU 上有多少条流在出字。","",
        "| 记录范围 | 隧道事件 | 窗口数 | 计分请求 | 完整返回 | 失败或未收全 | 收全比例 |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for label, batch in (("开发与诊断",[x for x in rows if not x["phase"]]),
                         ("正式选中",[x for x in rows if x["selected"]=="True"]),
                         ("正式其他尝试",[x for x in rows if x["phase"] and x["selected"]!="True"])):
        for hit in (False, True):
            items = [r for r in batch if r["affected"]==hit]
            if not items:
                continue
            n = sum(r["planned"] for r in items)
            k = sum(r["success"] for r in items)
            lines.append(f"| {label} | {'有' if hit else '未见'} | {len(items)} | {n} | {k} | {n-k} | {100*k/n:.2f}% |")
    lines+=["","## 时间重叠的回放","",
            "| 运行 | 本机开始时间 | 重启次数 | 收全 / 计划 |",
            "|---|---|---:|---:|"]
    for x in sorted(rows,key=lambda row:row["start_local"]):
        if x["affected"]:
            lines.append(f"| [{x['run_id']}](../{x['source']}) | {x['start_local'][5:19].replace('T',' ')} | "
                         f"{x['restarts']} | {x['success']} / {x['planned']} |")
    lines+=["","[时间戳与事件类别](../runs/WSL-transport-events-01/events.json) · [逐窗口核对](tunnel-incidents.csv) · "
            "[复算脚本](../analysis/tunnel_incidents.py)","",
            "在项目根目录执行 `python -B analysis/tunnel_incidents.py`。计算只访问本机文件，"
            "时延评分仍使用各自的单调时钟。该表不含问答质量与私有测试隧道。",""]
    (REPORT/"tunnel-incidents.md").write_text("\n".join(lines),encoding="utf8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--capture",action="store_true",help="Refresh sanitized event data on the original WSL host")
    args = cli.parse_args()
    if args.capture:
        capture()
    journal = json.loads(ARCHIVE.read_bytes())
    with (REPORT/"overall.csv").open(encoding="utf-8-sig") as stream:
        rows = [r for item in csv.DictReader(stream) if (r:=associate(item,journal)) is not None]
    if not rows:
        raise ValueError("no timed client replays for this journal")
    write_summary(rows)
    print(f"{len(rows)} replays, {sum(x['affected'] for x in rows)} overlapping tunnel events")


if __name__=="__main__":
    main()
