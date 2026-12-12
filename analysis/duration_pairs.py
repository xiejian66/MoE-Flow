"""Split each matched end-to-end duration into gateway-to-last-token and residual intervals."""
import csv
import json
from statistics import mean
from optimization_effects import ROOT, REPORT, table, window, p95
from realized_load import load, index


def difference(item, route, token):
    times=token["token_times_us"]
    start=route["server_us"]
    if (not item["done"] or item["tokens"]!=len(times) or not times
            or times[0]-start!=item["engine_first"] or item["prompt"]!=token["prompt_tokens"]
            or times[0]<start or any(y<x for x,y in zip(times,times[1:]))):
        raise ValueError("unmatched engine interval")
    total=item["visible_total"]
    core=times[-1]-start
    return dict(total=total,core=core,outside=total-core,first=item["engine_first"],
                decode=times[-1]-times[0],replica=route["replica"],route=start)


def sample(name):
    score,requests,source=window(name)
    folder=(ROOT/source).parent
    routes=index(load(folder/"routes.jsonl"))
    tokens=index(load(folder/"tokens.jsonl"))
    return score,requests,source,{k:difference(value,routes[k],tokens[k])
        for k,value in requests.items() if value["done"]}


def compare(row):
    a,x,path1,events=sample(row["parent"])
    b,y,path2,other=sample(row["child"])
    if (not a["manifest_sha256"]==b["manifest_sha256"]==row["manifest_sha256"]
            or x.keys()!=y.keys() or len(x)!=int(row["planned"]) or
            not a["window_duration_s"]==b["window_duration_s"]==float(row["window_s"])):
        raise ValueError("comparison does not have identical inputs")
    common=sorted(k for k in events.keys() & other.keys() if
                  (x[k]["tokens"],x[k]["prompt"])==(y[k]["tokens"],y[k]["prompt"]))
    if len(common)!=int(row["same_lengths"]) or len(common)!=len(x):
        raise ValueError("decomposition requires all planned requests to match")
    info={k:row[k] for k in ("scope","profile","parent","child","manifest_sha256")}
    result=dict(**info,planned=len(common),parent_source=path1,child_source=path2)
    samples=[]
    for label,data in (("parent",events),("child",other)):
        ticks=[data[k]["route"] for k in common]
        result[label+"_route_span_s"]=(max(ticks)-min(ticks))/1e6
        for key in ("total","core","first","decode","outside"):
            values=[data[k][key] for k in common]
            result[label+"_"+key+"_mean_s"]=mean(values)/1e6
            result[label+"_"+key+"_p95_s"]=p95(values)/1e6
    for k in common:
        delta={field+"_saved_us":events[k][field]-other[k][field]
               for field in ("total","core","first","decode","outside")}
        if (delta["total_saved_us"]!=delta["core_saved_us"]+delta["outside_saved_us"] or
                delta["core_saved_us"]!=delta["first_saved_us"]+delta["decode_saved_us"]):
            raise AssertionError("duration identity failed")
        raw={f"{side}_{field}_us":entry[k][field] for side,entry in (("parent",events),("child",other))
             for field in ("total","core","outside","first","decode")}
        samples.append(dict(**info,request_id=k,prompt=x[k]["prompt"],output=x[k]["tokens"],
                            before_group=events[k]["replica"],after_group=other[k]["replica"],**raw,**delta))
    for key in ("total","core","first","decode","outside"):
        values=[z[key+"_saved_us"] for z in samples]
        result[key+"_mean_saved_s"]=mean(values)/1e6
        result[key+"_earlier"]=sum(v>0 for v in values)
    if result["total_earlier"]!=int(row["visible_total_faster"]):
        raise ValueError("earlier completion count disagrees with paired WSL table")
    return result,samples


def selected(row):
    if row["scope"]=="development":
        return row["change"]=="S1 vs A2" and float(row["window_s"])==60
    if row["scope"]=="primary":
        return row["change"] in {"A1 → B", "A2 → B"}
    return row["profile"]=="mixed" and row["child"].endswith("-B-t1-mixed")


def description(x):
    if x["scope"]=="development":
        return f"开发 {x['planned']/60:g} 条/秒", "A2", "S1"
    if x["scope"]=="primary":
        _,_,repeat,parent,_=x["parent"].split("-")
        return "主负载 "+repeat.upper(),parent,"B"
    return "正式混合",x["parent"].split("-")[2],"B"


def mixed_groups(details):
    items=[r for r in details if r["scope"]=="supplementary" and r["profile"]=="mixed"
           and r["parent"].endswith("-A1-t1-mixed") and r["child"].endswith("-B-t1-mixed")]
    if not items:
        return []
    if len(items)!=96 or len({r["request_id"] for r in items})!=len(items):
        raise ValueError("expected one complete mixed A1/B comparison")
    groups=[]
    for label,samples in (("all",items),("short",[r for r in items if r["prompt"]<=2048]),
                           ("long",[r for r in items if r["prompt"]>2048])):
        if not samples:
            raise ValueError("missing input length stratum")
        row={k:samples[0][k] for k in ("parent","child","manifest_sha256")}
        row.update(bucket=label,n=len(samples),input_tokens=sum(x["prompt"] for x in samples),
                   output_tokens=sum(x["output"] for x in samples),
                   main=sum(x["after_group"]=="main" for x in samples),
                   aux=sum(x["after_group"]=="aux" for x in samples))
        if row["main"]+row["aux"]!=len(samples):
            raise ValueError("unexpected selected replica")
        for k in ("total","core","outside","first","decode"):
            for side in ("parent","child"):
                row[f"{side}_{k}_p95_us"]=p95([r[f"{side}_{k}_us"] for r in samples])
            row[k+"_mean_saved_us"]=mean(x[k+"_saved_us"] for x in samples)
            row[k+"_earlier"]=sum(x[k+"_saved_us"]>0 for x in samples)
        groups.append(row)
    return groups


def main():
    results=[]
    details=[]
    for row in table("optimization-effects.csv"):
        if selected(row) and int(row["same_lengths"])==int(row["planned"]):
            r,pairs=compare(row)
            results.append(r)
            details.extend(pairs)
    if sum(x["scope"]=="development" for x in results)!=4:
        raise ValueError("four short paired comparisons are required")
    groups=mixed_groups(details)
    for name,items in [("service-intervals.csv",results),("service-interval-requests.csv",details),
                       ("mixed-by-length.csv",groups)]:
        if not items:
            continue
        with (REPORT/name).open("w",encoding="utf-8-sig",newline="") as out:
            writer=csv.DictWriter(out,fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    lines=["# 一条回答省下的时间花在了哪里", "",
           "开发对照取四档七卡与六加二的短输入回放。正式对照取混合与主负载上八卡或七卡相对六加二的同轮记录。"
           "只分解两边收全所有请求、同一编号输入和输出 token 数都相同的完整配对。"
           "先对单条请求做减法，再取平均。节省为正，增加为负，单位为秒。", "",
           "| 试验 | 对照 → 候选 | 更早收全 | WSL 平均节省 | 选组到首 token | 首到末 token | 其余环节 |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for x in sorted(results,key=lambda r:(r["scope"]!="development",r["planned"])):
        what,who,to=description(x)
        lines.append(f"| {what} | [{who}](../{x['parent_source']}) → [{to}](../{x['child_source']}) | "
                     f"{x['total_earlier']}/{x['planned']} | {x['total_mean_saved_s']:+.3f} | "
                     f"{x['first_mean_saved_s']:+.3f} | {x['decode_mean_saved_s']:+.3f} | {x['outside_mean_saved_s']:+.3f} |")
    lines+=["","WSL 时长从实际发出到流完整结束。服务端在自己的单调时钟上，从网关记录选组到引擎提交首个 token，再从首个到最后一个 token。"
            "其余环节等于 WSL 时长减去这两段，包括发出到选组、最后提交到收全、两侧调度以及计时误差。不能把它全算作网络传输，也不能把三段 P95 相加。", "",
            "服务端区间包含排队。即使双方都收全，实际入场间隔不同仍会改变批量、等待和解码节奏。以下从两端分别看同一批请求的 P95 和网关选组的时间跨度。", "",
            "| 试验 | WSL 完整用时 P95 | 网关选组到末 token P95 | 首次到末次选组跨度 |",
            "|---|---:|---:|---:|"]
    for x in sorted(results,key=lambda r:(r["scope"]!="development",r["planned"])):
        label,a,b=description(x)
        what=f"{label} {a} → {b}"
        def two(k):
            return f"{x['parent_'+k]:.2f} → {x['child_'+k]:.2f}"
        lines.append(f"| {what} | {two('total_p95_s')} | {two('core_p95_s')} | {two('route_span_s')} |")
    if groups:
        lines+=["","## 混合请求中的长短输入", "",
                "按协议的 2,048 token 首字分界分组。每行对同一批请求比较八卡 W4 与六加二。"
                "主组和辅助组的数量来自六加二的选组记录。不同组的输出长度分布不同，跨行不能直接比较长短文的难易。", "",
                "| 输入 | 请求 | 总输出 token | 主组 / 辅助组 | WSL 更早收全 | 服务端更早完成 | WSL P95（秒） | 服务端 P95（秒） |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in groups:
            key={"all":"全部","short":"≤ 2,048","long":"> 2,048"}[r["bucket"]]
            line=f"| {key} | {r['n']} | {r['output_tokens']:,} | {r['main']} / {r['aux']} | {r['total_earlier']} | {r['core_earlier']} |"
            for metric in ("total","core"):
                a,b=(r[f"{side}_{metric}_p95_us"]/1e6 for side in ("parent","child"))
                line+=f" {a:.2f} → {b:.2f} |"
            lines.append(line)
        lines+=["","[分组明细](mixed-by-length.csv)。长输入仅有 12 条，最近秩 P95 即该组的最大观测值。"
                "这是一对独立冷启动的短轨迹，96 个请求共用各自的服务和链路，不能当成 96 次独立部署。"]
    lines+=["","[逐请求用时差](service-interval-requests.csv) · [各阶段统计](service-intervals.csv) · [其他单项比较](optimization-effects.md) · [未收全时的引擎配对](引擎配对.md)。"
            "运行 `python analysis/duration_pairs.py` 复算。"]
    (REPORT/"用时拆解.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(len(results),"fully matched comparisons,",len(details),"observations")


if __name__=="__main__":
    main()
