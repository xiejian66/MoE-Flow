"""Compare user-visible and engine timings on the same completed, equal-length requests."""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/"runs"
REPORT=ROOT/"report"
TIMES=("engine_gap","visible_gap","engine_tpot","engine_first","visible_first","visible_total")
UNITS={"engine_gap":1000,"visible_gap":1000,"engine_tpot":1000,
       "engine_first":1e6,"visible_first":1e6,"visible_total":1e6}


def table(name):
    with (REPORT/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save(name,rows):
    with (REPORT/name).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def events(path):
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def p95(values):
    return sorted(values)[math.ceil(.95*len(values))-1] if values else None


def pct(before,after):
    if before is None or after is None or before==0:
        return None
    return 100*(after/before-1)


@lru_cache(maxsize=12)
def window(rid):
    r=RUNS/rid
    d=r/("assembled" if (r/"assembled/score.json").is_file() else "engine")
    source=d/"score.json"
    s=json.loads(source.read_bytes())
    if s["client_run_id"]!=rid or not (s["send_valid"] and s["matched_engine"]):
        raise ValueError(f"not a matched arrival window {rid}")
    client=next(r/name for name in ("measure/replay/client.jsonl","replay/client.jsonl","client.jsonl")
                if (r/name).is_file())
    rows={}
    for row in events(d/"per-request.jsonl"):
        key=row["request_id"]
        if key in rows:
            raise ValueError(f"duplicate ID in {rid}")
        rows[key]=dict(done=row["status"]=="success",tokens=row["tokens"],prompt=row["input_tokens"],
                       engine_gap=row["server_itl_p95_us"],visible_gap=row["client_chunk_p95_us"],
                       engine_tpot=row["server_tpot_us"],visible_first=row["ttft_us"],
                       engine_first=None,visible_total=None)
    if len(rows)!=s["planned"] or sum(r["done"] for r in rows.values())!=s["success"]:
        raise ValueError(f"wrong planned or completed count for {rid}")
    routes={}
    for route in events(d/"routes.jsonl"):
        key=route["request_id"]
        if key in rows:
            if key in routes:
                raise ValueError(f"duplicate route in {rid}/{key}")
            routes[key]=route["server_us"]
    for token in events(d/"tokens.jsonl"):
        key=token["request_id"]
        if key in rows and rows[key]["done"]:
            times=token["token_times_us"]
            if (rows[key]["engine_first"] is not None or len(times)!=rows[key]["tokens"]
                    or key not in routes or not times or times[0]<routes[key]):
                raise ValueError(f"unexpected token evidence in {rid}/{key}")
            rows[key]["engine_first"]=times[0]-routes[key]
    for event in events(client):
        key=event["request_id"]
        if key in rows and rows[key]["done"]:
            if (rows[key]["visible_total"] is not None or event["status"]!="success"
                    or event["end_us"]<event["send_us"]):
                raise ValueError(f"inconsistent client timing for {rid}/{key}")
            rows[key]["visible_total"]=event["end_us"]-event["send_us"]
    if any(r["done"] and (r["visible_total"] is None or r["engine_first"] is None) for r in rows.values()):
        raise ValueError(f"missing completion times for {rid}")
    return s,rows,source.relative_to(ROOT).as_posix()


def compare(change,left,right,phase="development",profile="",rate="",round_id=""):
    a,x,src=window(left)
    b,y,dst=window(right)
    if (x.keys()!=y.keys() or any(a[k]!=b[k] for k in ("manifest_sha256","window_start_s",
                                                       "window_duration_s","lag_limit_ms"))):
        raise ValueError(f"arrival lists differ for {left} and {right}")
    complete=[key for key in x if x[key]["done"] and y[key]["done"]]
    common=[key for key in complete if x[key]["tokens"]==y[key]["tokens"]
            and x[key]["prompt"]==y[key]["prompt"]]
    row=dict(scope=phase,change=change,profile=profile,offered_rps=rate,round=round_id,
             parent=left,child=right,planned=len(x),parent_success=a["success"],child_success=b["success"],
             common_completed=len(complete),same_lengths=len(common),parent_passes=a["passes"],
             child_passes=b["passes"],window_s=a["window_duration_s"],manifest_sha256=a["manifest_sha256"],
             parent_source=src,child_source=dst)
    for label in TIMES:
        observed=[key for key in common if x[key][label] is not None and y[key][label] is not None]
        before=[x[key][label] for key in observed]
        after=[y[key][label] for key in observed]
        old,new=p95(before),p95(after)
        row[label+"_n"]=len(observed)
        row[label+"_before_us"]=old
        row[label+"_after_us"]=new
        row[label+"_pct"]=pct(old,new)
        row[label+"_faster"]=sum(q<p for p,q in zip(before,after))
        row[label+"_slower"]=sum(q>p for p,q in zip(before,after))
        row[label+"_median_paired_delta_us"]=median(q-p for p,q in zip(before,after)) if observed else None
    for name,field in (("output","output_tokens_s"),("goodput","goodput_rps")):
        row[name+"_before"]=a[field]
        row[name+"_after"]=b[field]
        row[name+"_pct"]=pct(a[field],b[field])
    return row


def frozen():
    path=REPORT/"frozen-schedule.csv"
    if not path.is_file():
        return
    groups=defaultdict(dict)
    for r in table(path.name):
        if r["status"]=="selected":
            key=tuple(r[k] for k in ("contract_sha256","phase","profile","offered_rps","round"))
            if r["variant"] in groups[key]:
                raise ValueError(f"multiple selected windows for {key} / {r['variant']}")
            groups[key][r["variant"]]=r["selected_run_id"]
    for (_,phase,profile,rate,idx),runs in groups.items():
        pairs=[(key,"B") for key in runs if key!="B"]
        pairs.extend([("A1","A2"),("A2","A3"),("A3","A4"),("A4","A5"),("A2","A5"),("A5","S1")])
        for parent,child in pairs:
            if parent in runs and child in runs:
                yield compare(parent+" → "+child,runs[parent],runs[child],phase,profile,rate,idx)


def aggregate(rows):
    groups=defaultdict(list)
    for r in rows:
        if r["scope"]=="development":
            continue
        key=tuple(r[k] for k in ("scope","change","profile","offered_rps"))
        groups[key].append(r)
    for key,g in groups.items():
        for metric in (*TIMES,"output","goodput"):
            changes=[r[metric+"_pct"] for r in g if r[metric+"_pct"] is not None]
            if not changes:
                continue
            direction=1 if metric in ("output","goodput") else -1
            yield dict(scope=key[0],change=key[1],profile=key[2],offered_rps=key[3],
                       metric=metric,available=len(changes),rounds=len(g),
                       median_pct=median(changes),min_pct=min(changes),max_pct=max(changes),
                       favored_child=sum(direction*value>0 for value in changes),
                       favored_parent=sum(direction*value<0 for value in changes),
                       pairs=" ".join(r["parent"]+"/"+r["child"] for r in g))


def fmt(row,metric):
    before,after=[row[metric+"_"+which+("_us" if metric in TIMES else "")] for which in ("before","after")]
    if before is None or after is None:
        return "—"
    unit=UNITS.get(metric,1)
    change=row[metric+"_pct"]
    text=f"{before/unit:.2f} → {after/unit:.2f}"
    if change is not None:
        text+=f" ({change:+.1f}%)"
    return text


def document(rows,summary):
    lines=["# 优化前后，用户实际能感受到什么变化","",
           "先看同一批请求的首字、出字间隔和整条回答用时，再核对吞吐、失败与质量。"
           "表中百分比是改动后的值相对原值的变化。时延下降和吞吐上升分别表示改善。","",
           "引擎按最终 token 计时，WSL 按收到的非空内容块计时。每条流先算相邻间隔 P95，再跨流取 P95。"
           "时延只比较两端都收全、输入和输出等长、该项均可观测的同 ID 请求。"
           "完整返回数、达标数和每秒窗内输出使用各自的全量口径。"
           "只要有请求失败，就应合看收全数，配对子集的时延不能代表失败请求。","",
           "达标数是满足本项目体验目标的请求数。短输入（最多 2048 token）首字至多 2 秒，"
           "长输入至多 8 秒。多 token 回答还要求有可测的内容块间隔，且该请求内间隔 P95 至多 100 毫秒。"
           "失败请求留在分母里。把达标数除以计分秒数，得到相同目标下每秒服务好的请求数。"
           "固定门槛用于比较体验和验收，间隔、首字、整条回答耗时和窗内产出的变化不依赖门槛。",""]
    if summary:
        lines+=["## 冻结后的重复测量","",
                "表格取每轮相对变化的中位数。方括号内为各轮相对变化的最小和最大百分比。"
                "轮间范围不代表置信区间。若某轮分母为零或缺少共同样本，标出有值的轮数。","",
                "| 条/秒 | 对照 → 改动 | 引擎间隔 | WSL 间隔 | WSL 首字 | WSL 完整回答 | 输出 token/s |",
                "|---:|---|---:|---:|---:|---:|---:|"]
        by_pair=defaultdict(dict)
        for r in summary:
            if r["scope"] not in ("primary","challenge"):
                continue
            count="" if r["available"]==r["rounds"] else f" {r['available']}/{r['rounds']} 轮"
            spread=f" [{r['min_pct']:+.1f}, {r['max_pct']:+.1f}]" if r["available"]>1 else " 单轮"
            by_pair[(float(r["offered_rps"]),r["change"])][r["metric"]]=f"{r['median_pct']:+.1f}%"+spread+count
        for (rate,change),items in sorted(by_pair.items()):
            lines.append(f"| {rate:g} | {change} | "+" | ".join(items.get(m,"—") for m in
                         ("engine_gap","visible_gap","visible_first","visible_total","output"))+" |")
        lines+=["","[各项中位变化和方向一致的轮数](optimization-summary.csv) · [逐项达标条件](acceptance.md) · "
                "[全部尝试](frozen-attempts.csv) · [按文档配对的质量](frozen-quality-pairs.csv)",""]
    lines+=["## 同负载逐轮对照","",
            "用运行 ID 打开原始分数。时延列的分母详见[逐指标配对表](optimization-effects.csv)。"
            "“共同”列为等长且两边都收全的请求数与计划到达数。"
            "整机产出统计落在服务端时间窗内的全部输出，包含预热时已开始的请求。"
            "短窗尤其容易受队列、排空时刻和链路波动影响。",""]
    for phase,title in (("primary","主负载"),("challenge","高负载"),("supplementary","低负载、混合和突发"),
                        ("development","开发与验证，含单次诊断")):
        subset=[r for r in rows if r["scope"]==phase]
        if not subset:
            continue
        lines += [f"### {title}","",
              "| 改动与原始记录 | 共同 | 引擎间隔 ms | WSL 间隔 ms | WSL 首字 s | WSL 完整回答 s | 输出 token/s | 收全 | 达标 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in subset:
            name=r["change"]
            if phase=="development":
                name+=f" · {r['child']}"
            else:
                name+=f" · {r['profile']} {r['offered_rps']}"+(f" R{r['round']}" if r["round"] else "")
            links=f"[前](../{r['parent_source']}) [后](../{r['child_source']})"
            metrics=" | ".join(fmt(r,k) for k in ("engine_gap","visible_gap","visible_first","visible_total","output"))
            lines.append(f"| {name} {links} | {r['same_lengths']}/{r['planned']} | {metrics} | "
                         f"{r['parent_success']} → {r['child_success']} | {r['parent_passes']} → {r['child_passes']} |")
        lines.append("")
    lines+=["首字从客户端发出请求到第一块内容，完整回答从发出请求到流结束。引擎首字从网关选组到首 token。"
            "配对表还提供按同 ID 计算的中位时差、变快数和变慢数。"
            "两个分组的 P95 之差与逐条相减后的中位数回答不同问题。","",
            "复算时先运行 `python -B analysis/development_pairs.py` 和 `python -B report/refresh.py`，"
            "再运行 `python -B analysis/optimization_effects.py`。",""]
    return "\n".join(lines)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--development-only",action="store_true")
    cli.add_argument("--out",type=Path,default=REPORT)
    a=cli.parse_args()
    rows=[compare(r["change"],r["parent"],r["child"]) for r in table("development-pairs.csv")]
    if not a.development_only:
        rows.extend(frozen())
    summary=list(aggregate(rows))
    a.out.mkdir(exist_ok=True,parents=True)
    save(a.out/"optimization-effects.csv",rows)
    if summary:
        save(a.out/"optimization-summary.csv",summary)
    (a.out/"optimization-effects.md").write_text(document(rows,summary),encoding="utf8")
    print(f"{len(rows)} paired observations across {window.cache_info().misses} reads, {len(summary)} formal summaries")


if __name__=="__main__":
    main()
