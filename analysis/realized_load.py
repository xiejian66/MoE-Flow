"""Show which offered requests reached the gateway, and when. Use sealed long windows only."""
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"eval"))
from score import index, load, percentile

RUNS = ROOT/"runs"
REPORT = ROOT/"report"


def clock_slopes(probes):
    """Feasible positive constant clock-rate ratios, with an unknown offset.

    Each sample s made between local instants l and r requires
    s - b*r <= offset <= s - b*l. Feasibility requires every lower
    bound on the offset to be <= every upper bound at that same b.
    """
    low,high = Fraction(0),None
    if any(x["end_us"]<x["start_us"] for x in probes):
        raise ValueError("invalid local time interval")
    for x in probes:
        for y in probes:
            ds=x["server_us"]-y["server_us"]
            dt=x["end_us"]-y["start_us"]
            if dt>0:
                low=max(low,Fraction(ds,dt))
            elif dt<0:
                limit=Fraction(ds,dt)
                high=min(high,limit) if high is not None else limit
            elif ds>0:
                return None
    if not low or high is None or low>high:
        return None
    return low,high


def clock_edges(probes,slopes,t):
    """Round outward over all feasible slopes, not a best-fit line."""
    low,high=slopes
    lower=max(x["server_us"]+min((t-x["end_us"])*b for b in (low,high)) for x in probes)
    upper=min(x["server_us"]+max((t-x["start_us"])*b for b in (low,high)) for x in probes)
    return math.floor(lower),math.ceil(upper)


def affine_envelope(probes, begin, end, stamps):
    """Sensitivity only. Allow any positive constant clock-rate ratio and offset."""
    if begin>=end:
        raise ValueError("invalid local time interval")
    empty = dict(probes=len(probes),affine_feasible=False,scale_lo=None,scale_hi=None,
                 affine_arrivals_lo=None,affine_arrivals_hi=None,affine_rps_lo=None,affine_rps_hi=None)
    slopes=clock_slopes(probes)
    if slopes is None:
        return empty
    low,high=slopes
    a,b=clock_edges(probes,slopes,begin)
    c,d=clock_edges(probes,slopes,end)
    certain=sum(b<=t<c for t in stamps)
    possible=sum(a<=t<d for t in stamps)
    return dict(probes=len(probes),affine_feasible=True,scale_lo=float(low),scale_hi=float(high),
                affine_arrivals_lo=certain,affine_arrivals_hi=possible,
                affine_rps_lo=float(certain*1_000_000/(high*(end-begin))),
                affine_rps_hi=float(possible*1_000_000/(low*(end-begin))))


def rate_bounds(stamps, start, stop):
    """Safe, intentionally loose envelope, with uncertain endpoints on one clock."""
    for edge in (start,stop):
        if not edge["lower_us"] <= edge["estimate_us"] <= edge["upper_us"]:
            raise ValueError("inconsistent clock endpoints")
    minimum = stop["lower_us"] - start["upper_us"]
    maximum = stop["upper_us"] - start["lower_us"]
    if maximum <= 0:
        raise ValueError("non-positive outer window")
    mandatory = sum(start["upper_us"] <= t < stop["lower_us"] for t in stamps)
    possible = sum(start["lower_us"] <= t < stop["upper_us"] for t in stamps)
    return mandatory*1e6/maximum, possible*1e6/minimum if minimum>0 else None


def assemble(run, item, digest):
    run = run.resolve()
    d = run/"assembled"
    s = json.loads((d/"score.json").read_bytes())
    audit = json.loads((d/"transport-audit.json").read_bytes())
    q = audit["measurement_arrivals"]
    records = index(load(d/"per-request.jsonl"))
    routes = index(load(d/"routes.jsonl"))
    tokens = index(load(d/"tokens.jsonl"))
    if (s["client_run_id"]!=run.name or audit["client_run_id"]!=run.name
            or not audit["manifest"]==s["manifest_sha256"]==item["manifest_sha256"]
            or not len(records)==s["planned"]==q["planned"]==sum(q["outcomes"].values())
            or not s["send_valid"] or not s["matched_engine"] or not tokens.keys()<=routes.keys()):
        raise ValueError("unmatched formal records")
    t0,t1 = s["server_start_us"],s["server_stop_us"]
    stamps = [x["server_us"] for x in routes.values()]
    inside = [x for x in stamps if t0<=x<t1]
    low, high = rate_bounds(stamps,s["start_edge"],s["stop_edge"])
    target = records.keys() & routes.keys()
    complete = {rid for rid in target if rid in tokens and tokens[rid]["finish_reason"]=="length"
                and len(tokens[rid]["token_times_us"])==256}
    returned = {rid for rid in records if records[rid]["status"]=="success"}
    if (len(records)-len(target)!=q["outcomes"].get("not_observed_at_gateway",0)
            or len(returned)!=s["success"] or not returned<=complete):
        raise ValueError("inconsistent return counts")
    itls = [records[rid]["server_itl_p95_us"] for rid in complete]
    first = [tokens[rid]["token_times_us"][0]-routes[rid]["server_us"] for rid in complete]
    late = sum(routes[rid]["server_us"]>=t1 for rid in target)
    early = sum(routes[rid]["server_us"]<t0 for rid in target)
    rates = dict(gateway_in_window=len(inside), gateway_rps=len(inside)*1e6/(t1-t0),
                 gateway_rps_lower=low, gateway_rps_upper=high)
    if rates["gateway_rps"] < low or high is not None and rates["gateway_rps"] > high:
        raise ValueError("rate is outside endpoint envelope")
    deltas = [b-a for a,b in zip([t0,*sorted(inside)],[*sorted(inside),t1])]
    m=run/"measure"
    probes=[p for edge in ("before","after") for p in json.loads((m/f"clock-{edge}.json").read_bytes())["probes"]]
    probes += [p for p in load(m/"replay/window-probes.jsonl") if "server_us" in p]
    origin=json.loads((m/"replay/client-meta.json").read_bytes())["origin_us"]
    begin=origin+round(s["window_start_s"]*1e6)
    sensitivity=affine_envelope(probes,begin,begin+round(s["window_duration_s"]*1e6),stamps)
    return dict(run_id=run.name,contract_sha256=digest,round=item["round"],variant=item["variant"],
                offered_rps=item["offered_rps"],planned=len(records),routed=len(target),
                not_routed=len(records)-len(target),before_window=early,after_window=late,
                engine_full=len(complete),engine_full_wsl_incomplete=len(complete-returned),
                wsl_complete=len(returned),wsl_timely=s["passes"],**rates,**sensitivity,
                max_pause_in_admission_s=max(deltas)/1e6,p95_engine_first_us_if_complete=percentile(first),
                p95_engine_gap_us_if_complete=percentile(itls),source=d.relative_to(ROOT).as_posix()+"/score.json")


def main():
    digest = hashlib.sha256((RUNS/"frozen-01/contract.json").read_bytes()).hexdigest()
    rows = []
    with (REPORT/"frozen-schedule.csv").open(encoding="utf-8-sig") as f:
        for item in csv.DictReader(f):
            if item["contract_sha256"]==digest and item["status"]=="selected" and item["profile"]=="steady-decode":
                rows.append(assemble(RUNS/item["selected_run_id"],item,digest))
    if not rows:
        raise ValueError("need selected long-window measurements")
    with (REPORT/"realized-load.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [
        "# 同样每秒发出多少条，服务器实际接到多少", "",
        "按 WSL 计划到达选取计分请求。表中前四个计数逐步缩小，覆盖计分期内应发送的所有请求。"
        "引擎完成要求以长度上限正常结束，并有 256 个真实输出 token。WSL 收全还要求完整收到响应。"
        "已算完但没收全的数量可以从两列相减。", "",
        "| 轮次与方案 | 计划 | 网关有记录 | 引擎完成 | WSL 收全 | 计划每秒 | 网关实际每秒（保守范围） | 最长无新选组 s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        upper = "未知" if r["gateway_rps_upper"] is None else f"{r['gateway_rps_upper']:.3f}"
        lines.append(f"| [R{r['round']} {r['variant']}](../{r['source']}) | {r['planned']} | {r['routed']} | "
                     f"{r['engine_full']} | {r['wsl_complete']} | {float(r['offered_rps']):g} | "
                     f"{r['gateway_rps']:.3f}（{r['gateway_rps_lower']:.3f}–{upper}） | "
                     f"{r['max_pause_in_admission_s']:.2f} |")
    lines += ["","另按服务器时钟对齐窗口，数窗内发生的全部选组事件并除以窗长。包括迟到且在窗内选组的预热请求，"
              "排除测量窗结束后才选组的请求。因此实际每秒条数可能有别于计分请求的网关记录数除以 620。"
              "最长空档包括左右边界到最近事件的间隔。下界用必在窗口的事件数除以最大窗长，上界用可能入窗的事件数除以最小窗长。"
              "它们只描述校时误差，不能替代轮间波动。","",
              "如果相同计划负荷下两种布局的实际入场量差异大，服务器的批量、排队和算子形状也会变化。"
              "只能描述这条链路下的端到端结果，不能直接把所有时延差归给布局。"
              "逐请求缺失和失败仍计入正式分母。","",
              "## 如果两台机器的时钟速率之比保持不变", "",
              "当大量校时探针超时时，只依赖事件先后顺序的正式区间可能很宽。下表另外假设每轮内两时钟满足 "
              "`服务器时间 = b × WSL 时间 + c`，其中 b 为正常数，不强制等于 1。服务器采样时间 s 一定在本机发送 l 和收到 r 之间，"
              "所以每个探针都要求 `s − b × r ≤ c ≤ s − b × l`。用所有成功探针约束 b 和 c，再按最宽可能边界计数。"
              "如果数据不足或互相矛盾，就不报该范围。这项敏感性分析不修改封存规则或验收分数。","",
              "| 轮次与方案 | 可用探针 | 窗内选组范围 | 相同时钟假设下的每秒选组数 |","|---|---:|---:|---:|"]
    for r in rows:
        counts=rate="无法约束"
        if r["affine_feasible"]:
            counts=f"{r['affine_arrivals_lo']}–{r['affine_arrivals_hi']}"
            rate=f"{r['affine_rps_lo']:.3f}–{r['affine_rps_hi']:.3f}"
        lines.append(f"| R{r['round']} {r['variant']} | {r['probes']} | {counts} | {rate} |")
    lines += ["","[逐窗原值](realized-load.csv) · [WSL 诊断](WSL链路.md) · "
              "[正式验收](acceptance.md) · [服务端定时放行](分流与链路.md)","","复算使用 `python analysis/realized_load.py`。"]
    (REPORT/"实际入场.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(f"{len(rows)} selected long windows")


if __name__=="__main__":
    main()
