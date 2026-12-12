"""Explain the full second-round pair without filtering its official results."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

from realized_load import ROOT, REPORT, RUNS, clock_edges, clock_slopes, index, load

MICROS = 1_000_000


def get(path):
    return json.loads(path.read_bytes())


def csv_rows(name):
    with (REPORT / name).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def quantile(values, q=.95):
    ordered=sorted(values)
    if not ordered or not 0<q<=1:
        raise ValueError("bad nearest rank")
    return ordered[math.ceil(q*len(ordered))-1]


def density(stamps, span=MICROS):
    """Maximum count in any half-open interval with the specified span."""
    if not stamps or span<=0:
        raise ValueError("no timestamps or bad window")
    ordered=sorted(stamps)
    left=peak=0
    for right,tick in enumerate(ordered):
        while tick-ordered[left]>=span:
            left+=1
        peak=max(peak,right-left+1)
    return peak


def timings(rid, digest):
    root=RUNS/rid
    run=root/"assembled"
    measure=root/"measure"
    replay=measure/"replay"
    score=get(run/"score.json")
    meta=get(replay/"client-meta.json")
    if not (score["matched_engine"] and score["send_valid"] and score["drain_confirmed"]
            and score["planned"]==score["success"]==1550
            and score["client_run_id"]==rid and score["window_duration_s"]==620
            and score["manifest_sha256"]==meta["manifest_sha256"]==digest):
        raise ValueError("expected the unfiltered complete 620-second window")
    begin=meta["origin_us"]+round(MICROS*score["window_start_s"])
    events=index(load(run/"per-request.jsonl"))
    routes=index(load(run/"routes.jsonl"))
    tokens=index(load(run/"tokens.jsonl"))
    clients=index(load(replay/"client.jsonl"))
    during=load(replay/"window-probes.jsonl")
    probes=[p for phase in ("before","after") for p in get(measure/f"clock-{phase}.json")["probes"]]
    probes.extend(p for p in during if "server_us" in p)
    slopes=clock_slopes(probes)
    if not slopes or len(events)!=score["planned"]:
        raise ValueError("clock constraints or request coverage failed")
    rows={}
    for key,x in events.items():
        c,r,t=clients[key],routes[key],tokens[key]
        times=t["token_times_us"]
        if (not t["finish_reason"]=="length" or not x["tokens"]==len(times)==256
                or not x["planned_us"]==c["scheduled_us"] or x["status"]!="success"
                or not x["input_tokens"]==c["input_tokens"]==r["input_tokens"]==t["prompt_tokens"]
                or not r["server_us"]<=times[0]<=times[-1]
                or c["chunks"][0]["at_us"]-c["send_us"]!=x["ttft_us"]):
            raise ValueError("inconsistent primary request "+key)
        total=c["end_us"]-c["send_us"]
        core=times[-1]-r["server_us"]
        # The pre-route and post-commit bounds are diagnostics in server units.
        # The central interval accounting above does not use cross-clock offsets.
        slo,shi=clock_edges(probes,slopes,c["send_us"])
        elo,ehi=clock_edges(probes,slopes,c["end_us"])
        before_low=max(0,r["server_us"]-shi)
        before_high=r["server_us"]-slo
        after_low=max(0,elo-times[-1])
        after_high=ehi-times[-1]
        if not (0<=before_low<=before_high and 0<=after_low<=after_high):
            raise ValueError("infeasible directional timing bounds")
        rows[key]=dict(offset_us=x["planned_us"]-begin, prompt=x["input_tokens"], group=r["replica"],
                       send_us=c["send_us"],route_us=r["server_us"],end_us=c["end_us"],
                       first_us=x["ttft_us"],total_us=total,server_us=core,other_us=total-core,
                       visible_gap_us=x["client_chunk_p95_us"],engine_gap_us=x["server_itl_p95_us"],
                       pass_slo=x["passes"],pre_lo_us=before_low,pre_hi_us=before_high,
                       post_lo_us=after_low,post_hi_us=after_high)
    if sum(r["pass_slo"] for r in rows.values())!=score["passes"]:
        raise ValueError("pass count changed")
    stats=dict(run=rid,probes=[(p["start_us"]-begin)/MICROS for p in during if "server_us" not in p],
               slopes=[float(x) for x in slopes],probe_count=len(probes),
               restarts=int(get(root/"tunnel-after.json")["NRestarts"])-int(get(root/"tunnel-before.json")["NRestarts"]))
    for field in ("send","route","end"):
        values=sorted(r[field+"_us"] for r in rows.values())
        stats[field+"_max_gap_s"]=max(b-a for a,b in zip(values,values[1:]))/MICROS
        stats[field+"_peak_per_s"]=density(values)
    return rows,stats


def pair(a,b):
    if a.keys()!=b.keys() or not a:
        raise ValueError("request sets differ")
    threshold=quantile(x["total_us"] for x in b.values())
    merged=[]
    for key in sorted(a,key=lambda k:a[k]["offset_us"]):
        if any(a[key][k]!=b[key][k] for k in ("offset_us","prompt")):
            raise ValueError("different prompt lengths or scheduled times")
        row=dict(request_id=key,offset_s=a[key]["offset_us"]/MICROS,prompt=a[key]["prompt"],
                 in_B_tail=b[key]["total_us"]>=threshold)
        for name,values in (("A2",a),("B",b)):
            row.update({name+"_"+k:v for k,v in values[key].items() if k not in ("offset_us","prompt")})
        merged.append(row)
    return merged


def summary(rows):
    result={}
    for cohort,group in (("all",rows),("B_tail",[r for r in rows if r["in_B_tail"]]),
                         ("others",[r for r in rows if not r["in_B_tail"]])):
        part=dict(count=len(group),begin_s=group[0]["offset_s"],last_s=group[-1]["offset_s"])
        part["main"]=sum(r["B_group"]=="main" for r in group)
        part["aux"]=sum(r["B_group"]=="aux" for r in group)
        for key in ("total","server","other","first","engine_gap","visible_gap"):
            field=key+"_us"
            av=[r["A2_"+field] for r in group]
            bv=[r["B_"+field] for r in group]
            part[key]=dict(faster=sum(y<x for x,y in zip(av,bv)),median_saving_us=median(x-y for x,y in zip(av,bv)))
            for label,v in (("A2",av),("B",bv)):
                part[key][label]=dict(mean=mean(v),median=median(v),p90=quantile(v,.9),
                                      p95=quantile(v),p99=quantile(v,.99))
        for tag in ("A2","B"):
            part[tag+"_passes"]=sum(r[tag+"_pass_slo"] for r in group)
            for stage in ("pre","post"):
                part[tag+"_"+stage+"_mean_s"]=[mean(r[f"{tag}_{stage}_{kind}_us"] for r in group)/MICROS
                                               for kind in ("lo","hi")]
        part["gained"]=sum(not r["A2_pass_slo"] and r["B_pass_slo"] for r in group)
        part["lost"]=sum(r["A2_pass_slo"] and not r["B_pass_slo"] for r in group)
        result[cohort]=part
    return result


def analyze():
    sha=hashlib.sha256((RUNS/"frozen-01/contract.json").read_bytes()).hexdigest()
    entries=[r for r in csv_rows("frozen-schedule.csv") if r["round"]=="2" and
             r["phase"]=="primary" and r["variant"] in {"A2","B"} and r["status"]=="selected"]
    if (len(entries)!=2 or {r["variant"] for r in entries}!={"A2","B"} or
            len({r["manifest_sha256"] for r in entries})!=1 or any(r["contract_sha256"]!=sha for r in entries)):
        raise ValueError("missing registered pair")
    run_ids={r["variant"]:r["selected_run_id"] for r in entries}
    digest=entries[0]["manifest_sha256"]
    a,left=timings(run_ids["A2"],digest)
    b,right=timings(run_ids["B"],digest)
    rows=pair(a,b)
    data=summary(rows)
    allr=data["all"]
    saved=next(r for r in csv_rows("optimization-effects.csv")
               if r["parent"]==left["run"] and r["child"]==right["run"])
    if (int(saved["same_lengths"])!=allr["count"] or int(saved["visible_total_faster"])!=allr["total"]["faster"]
            or int(saved["visible_total_before_us"])!=allr["total"]["A2"]["p95"]
            or int(saved["visible_total_after_us"])!=allr["total"]["B"]["p95"]):
        raise ValueError("disagrees with paired reporting")
    data.update(A2=left,B=right,contract_sha256=sha,manifest_sha256=digest)
    return rows,data


def fmt_range(values):
    return f"{values[0]:.2f} 至 {values[1]:.2f}"


def render(rows,data):
    group=data["all"]
    tail=data["B_tail"]
    a,b=data["A2"],data["B"]
    worst=max(rows,key=lambda r:r["B_total_us"])
    def metric(row,name,stat="mean",scale=MICROS):
        return " → ".join(f"{row[name][k][stat]/scale:.3f}" for k in ("A2","B"))
    labels={"all":"全部计分请求","B_tail":"六加二耗时达到 P95 的请求","others":"其余请求"}
    items=[("total","发送到收全","秒"),("server","选组到末 token","秒"),("other","其余环节","秒"),
           ("first","WSL 首字","秒"),("visible_gap","WSL 间隔","毫秒"),("engine_gap","引擎间隔","毫秒")]
    lines=["# 为什么大多数请求快了，完整回答 P95 却变长", "",
           f"同一清单、每秒 2.5 条、预热 40 秒、计分 620 秒、每条输出 256 个 token。"
           f"[七卡 A2](../runs/{a['run']}/assembled/score.json)与[六加二 B](../runs/{b['run']}/assembled/score.json)"
           f"各收全 {group['count']:,} 条。B 的主组接收 {group['main']} 条，辅助组接收 {group['aux']} 条。"
           "两边的计时都包含发送后的等待，跟踪到最后一条结束。", "",
           f"**{group['total']['faster']:,} 条更早答完，{group['visible_gap']['faster']:,} 条出字间隔缩短。** "
           f"逐条相减后，节省时间的中位数为 {group['total']['median_saving_us']/MICROS:.3f} 秒。"
           f"按完整的体验目标，{group['gained']} 条从未通过变为通过，{group['lost']} 条反向变化。"
           f"达标从 {group['A2_passes']:,} 增到 {group['B_passes']:,} 条，"
           f"折合每秒 {group['A2_passes']/620:.3f} → {group['B_passes']/620:.3f} 条。"
           "下表保留全部慢请求。", "",
           "| 七卡 → 六加二 | 均值 | 中位数 | P90 | P95 | P99 | 变快条数 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for field,label,unit in items:
        vals=[metric(group,field,q,1000 if unit=="毫秒" else MICROS) for q in ("mean","median","p90","p95","p99")]
        lines.append(f"| {label}（{unit}） | "+" | ".join(vals)+f" | {group[field]['faster']:,} |")
    lines+=["","间隔各自先在每条流内取 P95。WSL 用相邻可见内容块，引擎用最终提交的 token。"
            "按编号一一对应后比较的节省时间中位数，不等于两个分布的中位数之差。", "",
            "![完整长窗、最慢样本及实际选组节奏](figures/round2-tail.png)","",
            "## 慢请求集中在哪里", "",
            f"按最近秩定义，B 的完整回答 P95 为 {group['total']['B']['p95']/MICROS:.6f} 秒。"
            f"达到或超过它的 {tail['count']} 条全部计划在计分开始后第 {tail['begin_s']:.1f} 至 {tail['last_s']:.1f} 秒到达。"
            f"其中主组 {tail['main']} 条、辅助组 {tail['aux']} 条。这是按结果做的事后定位，"
            "下面三行始终用相同的请求编号比较。剩余样本单独列出用来解释均值，不能用来替换全量成绩。", "",
            "| 取样 | 条数 | 发送到收全均值（秒） | 选组到末 token 均值（秒） | 其余环节均值（秒） | 达标数 |",
            "|---|---:|---:|---:|---:|---:|"]
    for name,label in labels.items():
        part=data[name]
        lines.append(f"| {label} | {part['count']:,} | {metric(part,'total')} | {metric(part,'server')} | "
                     f"{metric(part,'other')} | {part['A2_passes']} → {part['B_passes']} |")
    lines+=["","“其余环节”按 WSL 实际发送到完整接收的时长，减去网关选组到引擎最后提交的时长。"
            "它包括到网关前的等待、网关读取和调度、最后提交后的交付及计时误差。"
            "每段在自己的单调时钟上计算，再对同一批取平均。这一步不依赖两端时钟的绝对偏移。", "",
            "## 计划均匀，实际入场并不均匀", "",
            "| 观察 | 七卡 | 六加二 |","|---|---:|---:|"]
    for key,label in (("send","WSL 发送请求头"),("route","网关选组"),("end","WSL 收全")):
        lines.append(f"| {label}最长相邻空档（秒） | {a[key+'_max_gap_s']:.3f} | {b[key+'_max_gap_s']:.3f} |")
        lines.append(f"| {label}任意连续一秒内最多条数 | {a[key+'_peak_per_s']} | {b[key+'_peak_per_s']} |")
    missing="、".join(f"{v:.1f}" for v in b["probes"])
    lines+=["",f"六加二在第 {missing} 秒附近的探针没有取得服务端时间。两边的测量前后 SSH 重启计数差分别为 "
            f"{a['restarts']} 和 {b['restarts']}。没有整条隧道重启记录仍可能有长时间停顿。"
            "发送以客户端请求头事件为准，网关选组发生在请求体读取之后。观测范围包括本机、隧道、网络和网关处理，"
            "单靠这些时间点无法把原因归给某段网络、某张卡或者某一种选路策略。", "",
            "## 用校时探针估算请求在哪段等待", "",
            f"这是对时钟假设的敏感性检查。假设每轮内两台机器的单调时钟可以用固定速率比和偏移表示。"
            f"七卡有 {a['probe_count']} 个带服务器时间的探针，六加二有 {b['probe_count']} 个。"
            "每个探针都要求服务器采样时刻落在本机开始和结束的对应区间内。保留所有可能的速率和偏移，"
            "对映射后的发送、收全时刻向外取界，不假设网络往返对称。以下区间属于同一组问题的平均等待时间界，"
            "并非统计置信区间。如果时钟在窗内发生非线性变化，请以上面各端独立计时为准。", "",
            "| 请求集合 | 七卡发送至选组 | 六加二发送至选组 | 七卡末 token 至收全 | 六加二末 token 至收全 |",
            "|---|---:|---:|---:|---:|"]
    for key,label in labels.items():
        part=data[key]
        vals=[fmt_range(part[tag+"_"+stage+"_mean_s"]) for stage in ("pre","post") for tag in ("A2","B")]
        lines.append(f"| {label}（秒） | "+" | ".join(vals)+" |")
    lines+=["",f"拿六加二最慢一条 `{worst['request_id']}` 练习。它计划在第 {worst['offset_s']:.1f} 秒发出，"
            f"总用时 {worst['B_total_us']/MICROS:.3f} 秒，选组到末 token 为 {worst['B_server_us']/MICROS:.3f} 秒。"
            f"按探针界，发送到选组估计为 {worst['B_pre_lo_us']/MICROS:.2f} 至 {worst['B_pre_hi_us']/MICROS:.2f} 秒。"
            f"在七卡上同编号总用时 {worst['A2_total_us']/MICROS:.3f} 秒。", "",
            "## 结论边界","",
            "本轮支持同计划下用户出字更流畅和按项目目标计的有效吞吐提高。整体产出近乎持平。"
            "客户端尾部等待明显加长，两个系统在时间线上实际接到的请求节奏不同。"
            "无法将收益或退化只归到布局，无法宣称所有轮次都更快，也没有验证持续 64 路。", "",
            f"[七卡校时记录](../runs/{a['run']}/measure/replay/window-probes.jsonl) · "
            f"[六加二校时记录](../runs/{b['run']}/measure/replay/window-probes.jsonl) · "
            "[逐条数据](round2-requests.csv) · [分组统计](round2-summary.json) · [复算](../analysis/paired_tail.py) · "
            "[正式验收含首轮](acceptance.md)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    rows,stats=analyze()
    with (REPORT/"round2-requests.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stats["requests_sha256"]=hashlib.sha256((REPORT/"round2-requests.csv").read_bytes()).hexdigest()
    (REPORT/"round2-summary.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    (REPORT/"第二轮长窗.md").write_text(render(rows,stats),encoding="utf8")
    print(len(rows),"paired requests,",stats["B_tail"]["count"],"in the descriptive tail")
