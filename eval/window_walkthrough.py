"""Rebuild one measured window from the original WSL and token events, without importing the scorer."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import shlex

ROOT = Path(__file__).resolve().parents[1]
LEVELS = (8, 16, 32, 64, 128, 256)
SECOND = 1_000_000
RECENT = 100_000


def check(actual, expected, field):
    if isinstance(actual, dict) and isinstance(expected, dict):
        for k,v in actual.items():
            if k not in expected:
                raise ValueError(f"missing {field}.{k}")
            check(v, expected[k], f"{field}.{k}")
        return
    if isinstance(actual,float) and isinstance(expected,(int,float)):
        if math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
            return
    if actual != expected:
        raise ValueError(f"{field}: recomputed {actual!r}, archived {expected!r}")


def rows(path):
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def keyed(records):
    out = {}
    for r in records:
        rid = r["request_id"]
        if rid in out:
            raise ValueError(f"duplicate request ID {rid}")
        out[rid] = r
    return out


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20), b""):
            sha.update(block)
    return sha.hexdigest()


def archived_path(arg):
    parts = Path(arg).parts
    p = ROOT.joinpath(*parts[parts.index("runs"):]).resolve()
    if not p.is_relative_to(ROOT/"runs"):
        raise ValueError(f"unexpected archive path: {arg}")
    return p


def estimate_edge(records, target):
    """Bracket by causality. Use exact rational interpolation between round-trip midpoints."""
    before = [r for r in records if r["end_us"]<=target]
    after = [r for r in records if r["start_us"]>=target]
    if not before or not after:
        raise ValueError("clock samples do not bracket the requested edge")
    a = max(before,key=lambda r:r["server_us"])
    b = min(after,key=lambda r:r["server_us"])
    lo,hi = a["server_us"],b["server_us"]
    u,v = (r["start_us"]+r["end_us"] for r in (a,b))
    if hi<lo or v<=u:
        raise ValueError("reversed clock samples")
    t = round(lo+Fraction((target*2-u)*(hi-lo),v-u))
    return dict(lower_us=lo,estimate_us=t,upper_us=hi),dict(wsl_target_us=target,before=a,after=b)


def window_bounds(replay,args,meta,start,stop):
    probes = []
    for flag in ("--clock","--clock-after"):
        clock = json.loads(archived_path(args[args.index(flag)+1]).read_bytes())
        for key in ("clock","client_boot_id"):
            if key in meta and key in clock:
                check(clock[key],meta[key],flag+" "+key)
        probes.extend(clock["probes"])
    probes.extend(r for r in rows(replay/"window-probes.jsonl") if "server_us" in r)
    left,a = estimate_edge(probes,meta["origin_us"]+start)
    right,b = estimate_edge(probes,meta["origin_us"]+stop)
    spans = {"estimate":(left["estimate_us"],right["estimate_us"]),
             "inner":(left["upper_us"],right["lower_us"]),
             "outer":(left["lower_us"],right["upper_us"])}
    if spans["estimate"][0]>=spans["estimate"][1]:
        raise ValueError("nonpositive mapped server duration")
    return left,right,spans,dict(start=a,stop=b)


def cohort(offset,start,stop):
    return "before" if offset<start else "measured" if offset<stop else "after"


def quantile(values,pct=95):
    values=sorted(x for x in values if x is not None)
    return values[(len(values)*pct-1)//100] if values else None


def tail_sample(times):
    """Return the actual two adjacent samples supplying the nearest-rank P95."""
    if len(times)<2:
        return None
    gaps=[b-a for a,b in zip(times,times[1:])]
    if min(gaps)<0:
        raise ValueError("non-monotone event times")
    value=quantile(gaps)
    i=gaps.index(value)
    return dict(n=len(gaps),rank=(len(gaps)*95+99)//100,p95_us=value,
                first_index_zero=i,from_us=times[i],to_us=times[i+1])


def intervals(times,end):
    """Only the latest non-first commit owns each microsecond, even when commits coincide."""
    if not isinstance(end,int) or any(not isinstance(t,int) for t in times):
        raise ValueError("expected integer microsecond timestamps")
    if times and (end<times[-1] or any(a>b for a,b in zip(times,times[1:]))):
        raise ValueError("invalid engine commit or end time")
    for i in range(1,len(times)):
        begin=times[i]
        until=min(begin+RECENT,times[i+1] if i+1<len(times) else end)
        if begin<until:
            yield begin,until


def integrate(events,windows,verify_point=None):
    """Add the wall time between consecutive changes to a distinct-stream histogram."""
    hist={key:Counter() for key in windows}
    active=0
    last=None
    points=set(t for w in windows.values() for t in w)
    points.update(t for t,delta in events.items() if delta)
    if verify_point:
        points.add(verify_point["server_us"])
    for t in sorted(points):
        if last is not None:
            for key,(a,b) in windows.items():
                if a<=last<t<=b:
                    hist[key][active]+=t-last
        active+=events.get(t,0)
        if verify_point and t==verify_point["server_us"]:
            check(active,len(verify_point["streams"]),"midpoint direct count")
        if active<0:
            raise ValueError("negative number of progressing requests")
        last=t
    check(active,0,"requests still credited after the final event")
    for key,(a,b) in windows.items():
        check(sum(hist[key].values()),max(0,b-a),key+" integrated duration")
    return hist


def duration_at_least(hist,k):
    return sum(us for count,us in hist.items() if count>=k)


def engine_events(folder,plan,windows):
    events=Counter()
    measured={}
    output={k:Counter() for k in windows}
    left,right=windows["estimate"]
    mid=(left+right)//2
    sample=dict(server_us=mid,streams=[])
    for r in rows(folder/"tokens.jsonl"):
        rid=r["request_id"]
        if rid in measured or rid not in plan:
            raise ValueError(f"duplicate or unknown engine ID: {rid}")
        times=r["token_times_us"]
        end=r["server_end_us"]
        check(len(times),len(r["token_ids"]),rid+" engine token count")
        for a,b in intervals(times,end):
            events[a]+=1
            events[b]-=1
            if not events[a]:
                del events[a]
            if not events[b]:
                del events[b]
        # Count once independently at the midpoint by looking backward, including a commit at mid.
        j=bisect_left(times,mid+1)-1
        if end>mid and j>=1 and times[j]>mid-RECENT:
            sample["streams"].append(dict(request_id=rid,token_index_zero=j,commit_us=times[j],end_us=end))
        counts={}
        for key,(a,b) in windows.items():
            counts[key]=max(0,bisect_left(times,b)-bisect_left(times,a))
            output[key][plan[rid]["cohort"]]+=counts[key]
        measured[rid]=dict(tokens=len(times),first=times[0] if times else None,
                           last=times[-1] if times else None,end=end,finish_reason=r.get("finish_reason"),
                           in_window=counts,before=bisect_left(times,left),after=len(times)-bisect_left(times,right),
                           tpot=(times[-1]-times[0])/(len(times)-1) if len(times)>1 else None,
                           itl=tail_sample(times))
    hist=integrate(events,{key:windows[key] for key in ("estimate","inner")},sample)
    return measured,output,hist,sample


def request(plan,client,engine):
    rid=plan["request_id"]
    target=plan["scheduled_us"]
    if client:
        check(client["scheduled_us"],target,rid+" WSL schedule")
    chunks=client.get("chunks",[])
    visible=[b["at_us"] for b in chunks]
    sent=client.get("send_us")
    status=client.get("status","missing")
    ttft=visible[0]-sent if visible and sent is not None else None
    gap=tail_sample(visible)
    prompt=client.get("usage",{}).get("prompt_tokens",plan["input_tokens"])
    token_count=client.get("usage",{}).get("completion_tokens")
    count=engine["tokens"] if engine else token_count
    single=count==1 and client.get("finish_reason")=="stop"
    threshold=(2 if prompt<=2048 else 8)*SECOND
    ttft_ok=ttft is not None and 0<=ttft<=threshold
    stream_ok=gap["p95_us"]<=RECENT if gap else single
    reason=("transport_or_incomplete" if status!="success" else
            "pass" if ttft_ok and stream_ok else
            "stream_only" if ttft_ok else "ttft_only" if stream_ok else "ttft_and_stream")
    result=dict(request_id=rid,planned_us=target,status=status,passes=reason=="pass",input_tokens=prompt,
                ttft_us=ttft,ttft_ok=ttft_ok,stream_ok=stream_ok,single=single,tokens=count,
                send_late_us=sent-target if sent is not None else None,
                dispatch_late_us=client["dispatch_us"]-target if client else None,
                client_chunk_p95_us=gap["p95_us"] if gap else None,
                server_itl_p95_us=engine["itl"]["p95_us"] if engine and engine["itl"] else None,
                server_tpot_us=engine["tpot"] if engine else None,token_record=bool(engine),
                prompt_count_matches=prompt==plan["input_tokens"],
                usage_output_count_matches=count==token_count if token_count is not None else True)
    example=dict(reason=reason,arrival_offset_us=plan["arrival_offset_us"],cohort=plan["cohort"],
                 ttft_limit_us=threshold,send_us=sent,first_visible_us=visible[0] if visible else None,
                 visible_blocks=len(chunks),visible_gap=gap,engine=engine,**result)
    return result,example


def client_events(replay,folder,plan,engine):
    archived=keyed(rows(folder/"per-request.jsonl"))
    check(set(archived),{k for k,v in plan.items() if v["cohort"]=="measured"},"arrival IDs")
    seen=set()
    results=[]
    examples={}
    def add(rid,client):
        if rid in seen or rid not in plan:
            raise ValueError(f"duplicate or unknown WSL ID: {rid}")
        seen.add(rid)
        detail,example=request(plan[rid],client,engine.get(rid))
        if rid in archived:
            check(detail,archived.pop(rid),rid)
            results.append(detail)
            category=example["reason"]
            if category not in examples or example["planned_us"]<examples[category]["planned_us"]:
                examples[category]=example
    for c in rows(replay/"client.jsonl"):
        add(c["request_id"],c)
    for rid in plan.keys()-seen:
        add(rid,{})
    if archived:
        raise ValueError("unchecked request records")
    return results,examples


def summarize(results,span,lag_ms):
    if not results or span<=0:
        raise ValueError("empty WSL window")
    def metric(key,rank=95):
        return quantile((r[key] for r in results),rank)
    reasons=Counter()
    for r in results:
        if r["status"]!="success":
            reasons["transport_or_incomplete"]+=1
        elif not r["passes"]:
            reasons["ttft_only" if r["stream_ok"] else "stream_only" if r["ttft_ok"] else "ttft_and_stream"]+=1
    passes=len(results)-sum(reasons.values())
    check(passes,sum(r["passes"] for r in results),"pass decomposition")
    send,dispatch=metric("send_late_us",99),metric("dispatch_late_us",99)
    valid=all(t is not None and t<=lag_ms*1000 for t in (send,dispatch)) and all(
        r["status"]!="missing" and r["prompt_count_matches"] for r in results)
    return dict(planned=len(results),success=sum(r["status"]=="success" for r in results),
                passes=passes,pass_ratio=passes/len(results),goodput_rps=passes*SECOND/span,
                p95_ttft_us=metric("ttft_us"),p95_of_request_chunk_p95_us=metric("client_chunk_p95_us"),
                p95_of_request_itl_p95_us=metric("server_itl_p95_us"),p95_tpot_us=metric("server_tpot_us"),
                send_late_p99_us=send,dispatch_late_p99_us=dispatch,send_valid=valid,
                single=sum(r["single"] for r in results),
                failure_reasons={k:reasons[k] for k in ("ttft_only","stream_only","ttft_and_stream","transport_or_incomplete")})


def window_stats(hist,windows,output):
    durations={k:max(0,b-a) for k,(a,b) in windows.items()}
    nominal,inner,outer=(durations[k] for k in ("estimate","inner","outer"))
    counts={k:sum(o.values()) for k,o in output.items()}
    for key in windows:
        counts.setdefault(key,0)
    at_least={str(k):duration_at_least(hist["estimate"],k) for k in LEVELS}
    minimum={str(k):duration_at_least(hist["inner"],k) for k in LEVELS}
    all_counts=hist["estimate"]
    cumulative=0
    for k in sorted(all_counts,reverse=True):
        cumulative+=all_counts[k]
        if 10*cumulative>=9*nominal:
            k90=k
            break
    progress=dict(window_us=nominal,progress_interval_us=RECENT,
                  mean_progressing=sum(v*k for k,v in all_counts.items())/nominal,
                  peak_progressing=max(all_counts),
                  fraction_at_or_above={k:v/nominal for k,v in at_least.items()},
                  duration_us_by_progressing_count={str(k):v for k,v in sorted(all_counts.items())})
    summary=dict(engine_window_s=nominal/SECOND,output_tokens_s=counts["estimate"]*SECOND/nominal,
                 output_tokens_bounds=[counts["inner"],counts["outer"]],
                 output_rate_bounds_tps=[counts["inner"]*SECOND/outer,counts["outer"]*SECOND/inner if inner else None],
                 server_window_duration_bounds_s=[inner/SECOND,outer/SECOND],
                 progress=progress,guaranteed_coverage_lower_bound={k:v/outer for k,v in minimum.items()})
    calculations=dict(window_lengths_us=durations,window_token_count=counts,contributions=output,
                      estimated_us_at_least=at_least,inner_us_at_least=minimum,
                      inner_duration_histogram_us=dict(sorted(hist["inner"].items())),
                      k90_estimate=k90)
    return summary,calculations


def multi_token(chunks,tokens,decode):
    """Require unique prefix matches at both block edges; never re-encode a block in isolation."""
    ids=tokens["token_ids"]
    text="".join(b["text"] for b in chunks)
    if decode(ids)!=text or not chunks:
        return None
    ends=defaultdict(list)
    for n in range(len(ids)+1):
        part=decode(ids[:n])
        if text.startswith(part):
            ends[len(part)].append(n)
    offset=0
    for i,chunk in enumerate(chunks):
        before=ends[offset]
        offset+=len(chunk["text"])
        after=ends[offset]
        if len(before)==len(after)==1 and after[0]-before[0]>1:
            a,b=before[0],after[0]
            return dict(index_zero=i,text=chunk["text"],visible_wsl_us=chunk["at_us"],
                        prior_visible_wsl_us=chunks[i-1]["at_us"] if i else None,
                        end_byte=chunk.get("end_byte"),token_range_zero_half_open=[a,b],
                        token_ids=ids[a:b],engine_commit_us=tokens["token_times_us"][a:b],
                        method="unique decoded prefix at both block edges and exact whole output")
    return None


def illustrations(replay,folder,plan,engine,left,right,tokenizer):
    # Keep a small set of full records; every other request has already been reduced to scalars.
    verified=[]
    crossing=[]
    outgoing=[]
    for rid,r in engine.items():
        if not r["tokens"]:
            continue
        if plan[rid]["cohort"]=="before" and r["first"]<left["estimate_us"]<=r["last"]:
            crossing.append(rid)
            if r["first"]<left["lower_us"] and r["last"]>=left["upper_us"]:
                verified.append(rid)
        if plan[rid]["cohort"]=="measured" and r["in_window"]["estimate"] and r["after"]:
            outgoing.append(rid)
    ids=list(dict.fromkeys(verified[:8]+crossing[:8]+outgoing[:3]))
    for rid,p in plan.items():
        if len(ids)>=24:
            break
        if p["cohort"]=="measured" and rid not in ids:
            ids.append(rid)
    select=set(ids)
    targets=keyed(r for r in rows(folder/"tokens.jsonl") if r["request_id"] in select)
    clients=keyed(r for r in rows(replay/"client.jsonl") if r["request_id"] in select)
    def describe(rid):
        _,example=request(plan[rid],clients.get(rid,{}),engine[rid])
        example.update(straddles_every_possible_start=rid in verified)
        return example
    first=verified or crossing
    data=dict(verified_start_crossings=len(verified),estimated_start_crossings=len(crossing),
              estimated_end_crossings=len(outgoing),entering=describe(first[0]) if first else None,
              leaving=describe(outgoing[0]) if outgoing else None,multiple_tokens=None)
    expected=next(f["sha256"] for f in json.loads((ROOT/"setup/model-manifest.json").read_bytes())["files"]
                  if f["name"]=="tokenizer.json")
    check(digest(tokenizer),expected,"Qwen tokenizer SHA-256")
    from tokenizers import Tokenizer
    decoder=Tokenizer.from_file(str(tokenizer))
    data["checked_candidate_ids"]=[]
    for rid in ids:
        data["checked_candidate_ids"].append(rid)
        c=clients.get(rid,{})
        if c.get("status")!="success" or rid not in targets:
            continue
        chunk=multi_token(c["chunks"],targets[rid],decoder.decode)
        if chunk:
            data["multiple_tokens"]=dict(request_id=rid,tokenizer_sha256=expected,
                                          stream_id=c.get("stream_id"),**chunk)
            if rid in first:
                data["entering"]=describe(rid)
            break
    return data


def audit(path,tokenizer):
    path=path.resolve()
    if path.name in ("engine","assembled"):
        folder=path
    else:
        folder=next((path/k for k in ("assembled","engine") if (path/k/"score.json").exists()),None)
    if not folder:
        raise ValueError(f"missing assembled performance run: {path}")
    args=json.loads((folder/"assemble-command.json").read_bytes())
    manifest,replay=map(archived_path,args[1:3])
    meta=json.loads((replay/"client-meta.json").read_bytes())
    if meta["workload"]=="quality" or not replay.is_relative_to(folder.parent):
        raise ValueError("expected a WSL replay from this performance run")
    start=round(float(args[args.index("--start-s")+1])*SECOND)
    span=round(float(args[args.index("--duration-s")+1])*SECOND)
    lag=float(args[args.index("--lag-limit-ms")+1])
    stop=start+span
    for flag,value in [("--window-start-s",start),("--window-duration-s",span)]:
        if flag in meta["command"]:
            check(round(float(meta["command"][meta["command"].index(flag)+1])*SECOND),value,flag)
    sha=digest(manifest)
    check(sha,meta["manifest_sha256"],"client arrival manifest")
    left,right,windows,brackets=window_bounds(replay,args,meta,start,stop)
    plan=keyed(dict(request_id=m["request_id"],input_tokens=m["input_tokens"],arrival_offset_us=m["arrival_offset_us"],
                    scheduled_us=meta["origin_us"]+m["arrival_offset_us"],cohort=cohort(m["arrival_offset_us"],start,stop))
               for m in rows(manifest))
    engine,output,hist,sample=engine_events(folder,plan,windows)
    results,examples=client_events(replay,folder,plan,engine)
    routes=set(keyed({"request_id":r["request_id"]} for r in rows(folder/"routes.jsonl")))
    matched=(routes==engine.keys() and all((r["status"]!="success" and r["ttft_us"] is None) or
             (r["token_record"] and r["usage_output_count_matches"]) for r in results))
    totals=summarize(results,span,lag)
    stats,calc=window_stats(hist,windows,output)
    totals.update(stats,client_run_id=folder.parent.name,manifest_sha256=sha,workload=meta["workload"],
                  window_start_s=start/SECOND,window_duration_s=span/SECOND,lag_limit_ms=lag,
                  server_start_us=left["estimate_us"],server_stop_us=right["estimate_us"],start_edge=left,
                  stop_edge=right,tokens_matched=len(engine),route_count=len(routes),matched_engine=matched)
    drain=replay.parent/"drain.jsonl"
    if drain.is_file():
        observations=list(rows(drain))
        totals["drain_confirmed"]=bool(observations and observations[-1].get("drained"))
    score=json.loads((folder/"score.json").read_bytes())
    check(totals,score,"score")
    check(set(totals["progress"]["duration_us_by_progressing_count"]),
          set(score["progress"]["duration_us_by_progressing_count"]),"histogram bins")
    illustrations_data=illustrations(replay,folder,plan,engine,left,right,tokenizer)
    return dict(recomputed=totals,calculation=calc,clock_brackets=brackets,examples=examples,midpoint=sample,
                arrivals=Counter(x["cohort"] for x in plan.values()),illustrations=illustrations_data,
                archived_only=dict(accepted_levels=score["accepted_levels"],
                                   certified_queue_stable=score["queue_edge_bounds"]["certified_stable"]),
                source=dict(folder=folder.relative_to(ROOT).as_posix(),replay=replay.relative_to(ROOT).as_posix(),
                            manifest=manifest.relative_to(ROOT).as_posix()))


def show(value):
    if isinstance(value,bool):
        return "是" if value else "否"
    return "缺失" if value is None else str(value)


def walkthrough(data):
    s,c=data["recomputed"],data["calculation"]
    counts=c["window_token_count"]
    length=c["window_lengths_us"]
    total=length["estimate"]
    output=c["contributions"]["estimate"]
    probes=data["clock_brackets"]
    start,stop=s["start_edge"],s["stop_edge"]
    progress=s["progress"]
    archive=data["archived_only"]
    arrivals=data["arrivals"]
    reasons=s["failure_reasons"]
    short=s["workload"]!="formal" or length["inner"]<600*SECOND
    qualifier="开发短窗" if short and s["workload"]=="development" else "开环回放"
    lines=[f"# {qualifier}的手算核对 · `{s['client_run_id']}`","",
           f"按计划到达计分，{s['passes']}/{s['planned']} 条达标（{s['pass_ratio']:.2%}）。"
           f"按服务器提交时刻计产出，估计窗内共 {counts['estimate']:,} 个 token。"
           f"估计窗有至少九成时间达到的最大整数并发为 {c['k90_estimate']} 路。","",
           ("**这份回放只供手算与诊断，不能据此认定正式持续并发档位。**" if short else
            "**正式档位另需满足请求达标率、计时、稳态队列和排空要求。**"),
           "下文时刻与时间差均为微秒。WSL 和服务器各有独立的单调时钟，不能直接相减。","",
           "## 1. 先定到达分母","",
           f"到达清单有 {sum(arrivals.values())} 条。按相对计划时刻取左闭右开区间 "
           f"[{s['window_start_s']:g}, {s['window_start_s']+s['window_duration_s']:g}) 秒。"
           f"去掉窗前 {arrivals['before']} 条和窗后 {arrivals['after']} 条后，保留 {arrivals['measured']} 条。"
           f"WSL 对应的绝对区间为 [{probes['start']['wsl_target_us']}, {probes['stop']['wsl_target_us']})。"
           "晚发、跨窗结束和失败都不会把已入选的请求移出分母。","",
           f"完整返回 {s['success']} 条。未完整返回 {reasons['transport_or_incomplete']} 条，"
           f"仅首字超限 {reasons['ttft_only']} 条，仅间隔不合格 {reasons['stream_only']} 条，"
           f"两项均不合格 {reasons['ttft_and_stream']} 条。"
           f"有效吞吐为 {s['passes']} ÷ {s['window_duration_s']:g} = {s['goodput_rps']:.4f} 条/秒。"
           f"调度偏差和发送偏差的 P99 分别为 {show(s['dispatch_late_p99_us'])} 和 {show(s['send_late_p99_us'])}，"
           f"限值为 {s['lag_limit_ms']*1000:g}。本轮{'通过' if s['send_valid'] else '未通过'}发压有效性检查。","",
           "## 2. 手算客户端首字与流内间隔","",
           "每类结果取计划最早的一条。首字耗时为首个非空内容块时刻减去请求头发出时刻。"
           "输入不超过 2048 个 token 时限 2 秒，更长时限 8 秒。把相邻可见内容块间隔从小到大排列，"
           "取序号 ⌈0.95 × 间隔数⌉，序号从 1 开始，门槛为 100,000 微秒。"
           "单 token 自然结束可只看首字。多 token 只有一个可见块时无法验证间隔，计为不达标。","",
           "| 请求 ID | 输入 token | WSL 首字计算 | 间隔数 / 序号 | 实际提供 P95 的两个 WSL 时刻 | 结果 |",
           "|---|---:|---|---:|---|---|"]
    labels={"pass":"达标","ttft_only":"仅首字超限","stream_only":"仅间隔不合格",
            "ttft_and_stream":"均不合格","transport_or_incomplete":"未完整返回"}
    for kind in labels:
        r=data["examples"].get(kind)
        if not r:
            continue
        g=r["visible_gap"]
        first=(f"{r['first_visible_us']} − {r['send_us']} = {r['ttft_us']}" if r["ttft_us"] is not None else "缺失")
        rank=f"{g['n']} / {g['rank']}" if g else "—"
        gap=f"{g['to_us']} − {g['from_us']} = {g['p95_us']}" if g else "—"
        lines.append(f"| `{r['request_id']}` | {r['input_tokens']} | {first} | {rank} | {gap} | {labels[kind]} |")
    lines.extend(["","服务器侧另外计算相邻真实 token 提交的 ITL，以及首枚到末枚之间的平均间隔 TPOT。"
                  "下面的 P95 同样按从小到大的序号取值。","",
                  "| 请求 ID | 引擎 ITL 序号 / 间隔数 | 对应的两个服务器时刻 | TPOT |",
                  "|---|---:|---|---|"])
    for r in data["examples"].values():
        e=r["engine"]
        if e and e["itl"]:
            t=e["itl"]
            lines.append(f"| `{r['request_id']}` | {t['rank']} / {t['n']} | {t['to_us']} − {t['from_us']} = {t['p95_us']} | "
                         f"({e['last']} − {e['first']}) ÷ {e['tokens']-1} = {e['tpot']:.2f} |")
    lines.extend(["","## 3. 恢复服务器窗口","",
                  "对每个 WSL 边界，找出边界前已收到响应的最晚服务器采样和边界后才发出探针的最早服务器采样。"
                  "两者给出上下界。用两次探针各自的 WSL 往返中点线性插值，结果取最近的整数微秒。"
                  "原始探针见 `walkthrough.json` 的 `clock_brackets`。","",
                  "| 边界 | WSL 目标 | 服务器下界 | 估计值 | 服务器上界 |","|---|---:|---:|---:|---:|"])
    for name,tag,edge in (("起点","start",start),("终点","stop",stop)):
        lines.append(f"| {name} | {probes[tag]['wsl_target_us']} | {edge['lower_us']} | {edge['estimate_us']} | {edge['upper_us']} |")
    lines.extend(["",f"服务器估计窗长为 {stop['estimate_us']} − {start['estimate_us']} = {total:,}。"
                  f"最晚起点至最早终点构成内窗，长 {length['inner']:,}。最早起点至最晚终点构成外窗，长 {length['outer']:,}。","",
                  "## 4. 按提交时刻统计产出","",
                  "逐请求统计左闭右开服务器窗口内的最终提交，包含首枚和同一时刻提交的多枚 token。"
                  "按同一请求 ID 只取一次终态，避免 PP 两段重复计算。","",
                  f"窗前到达贡献 {output['before']:,}，计分到达贡献 {output['measured']:,}，窗后到达贡献 {output['after']:,}。"
                  f"估计吞吐为 {counts['estimate']:,} × 1,000,000 ÷ {total:,} = {s['output_tokens_s']:.4f} token/秒。"
                  f"内窗有 {counts['inner']:,} 枚、外窗有 {counts['outer']:,} 枚。"
                  f"交叉使用最少枚数与最长时长、最多枚数与最短时长，速率范围为 "
                  f"[{s['output_rate_bounds_tps'][0]:.4f}, {show(round(s['output_rate_bounds_tps'][1],4) if length['inner'] else None)}] token/秒。",""])
    demo=data["illustrations"]
    for field,caption in (("entering","从预热跨过起点"),("leaving","从计分窗跨过终点")):
        item=demo[field]
        if not item:
            lines.extend([f"本轮没有可核实的“{caption}”样例。",""])
            continue
        e=item["engine"]
        membership="计入" if item["cohort"]=="measured" else "不计入"
        lines.extend([f"**{caption}** · `{item['request_id']}` 的计划到达偏移为 {item['arrival_offset_us']}，"
                      f"{membership}达标分母。首末提交为 {e['first']} 和 {e['last']}。"
                      f"从 {e['tokens']} 枚中扣除估计窗前的 {e['before']} 枚与终点起的 {e['after']} 枚，"
                      f"窗内剩 {e['in_window']['estimate']} 枚，保守范围为 [{e['in_window']['inner']}, {e['in_window']['outer']}]。",""])
    lines.extend(["## 5. 一个可见内容块可能对应多枚 token",""])
    block=demo["multiple_tokens"]
    if block:
        a,b=block["token_range_zero_half_open"]
        interval=block["engine_commit_us"][-1]-block["engine_commit_us"][0]
        lines.extend([f"`{block['request_id']}` 的第 {block['index_zero']+1} 个非空内容块为 "
                      f"`{json.dumps(block['text'],ensure_ascii=False)}`，WSL 在 {block['visible_wsl_us']} 看到整块内容。"
                      f"包含第 {a+1} 至 {b} 枚 token。服务器按顺序提交 ID `{block['token_ids']}`，"
                      f"时刻分别为 `{block['engine_commit_us']}`，首末相隔 {interval:,} 微秒。","",
                      "使用已核对哈希的同一 tokenizer 解码引擎实际输出 ID，要求全文与 WSL 拼接结果一致。"
                      "在该块前后，两个已见文本前缀各自只匹配一个 token 边界。"
                      "这能确认块覆盖的 token 数，无法反推出块内各枚 token 在本机分别到达的时刻。",""])
    else:
        lines.extend(["检查的候选中没有找到前后边界均唯一的多 token 内容块，未据文本长度推断枚数。",""])
    sample=data["midpoint"]
    lines.extend(["## 6. 从单路进展算持续并发","",
                  "排除每路首枚 token。此后每次提交从提交时刻开始给该请求计时，至下一次提交、100 ms 到期、请求结束三者中的最早时刻。"
                  "每段左闭右开，相邻提交不会重复占用同一路。同一时刻的所有开始和结束合并，再累计到下一时刻之间的时长。","",
                  f"在估计窗中点 {sample['server_us']}，逐请求向前检查过去 100 ms 内是否有非首枚提交且请求尚未终结，"
                  f"直接数到 {len(sample['streams'])} 路，与时间积分中的同一时刻相符。明细见 JSON 的 `midpoint.streams`。","",
                  f"估计窗平均 {progress['mean_progressing']:.3f} 路，峰值 {progress['peak_progressing']} 路。"
                  "各档估计占比等于该档及以上的持续时间除以估计窗长。保守下界用内窗达档时长除以外窗时长。","",
                  "| K | 估计窗中至少 K 路的微秒数 | 估计占比 | 内窗中至少 K 路的微秒数 | 保守下界 |",
                  "|---:|---:|---:|---:|---:|"])
    for k,v in c["estimated_us_at_least"].items():
        lines.append(f"| {k} | {v:,} | {v/total:.4%} | {c['inner_us_at_least'][k]:,} | {s['guaranteed_coverage_lower_bound'][k]:.4%} |")
    k90=c["k90_estimate"]
    hist=progress["duration_us_by_progressing_count"]
    at=sum(v for k,v in hist.items() if int(k)>=k90)
    queue=archive["certified_queue_stable"]
    queue_text="无法确认队列稳定" if queue is None else "队列稳定认证通过" if queue else "队列稳定认证未通过"
    lines.extend(["",f"以 64 路为例，把直方图中路数不足 64 的各桶求和，得到 {total-c['estimated_us_at_least']['64']:,} 微秒。"
                  f"用 1 减去这个数与 {total:,} 的比值即可复算该档。"
                  f"保守下界为 {c['inner_us_at_least']['64']:,} ÷ {length['outer']:,} = {s['guaranteed_coverage_lower_bound']['64']:.4%}，"
                  f"{'达到' if s['guaranteed_coverage_lower_bound']['64']>=.9 else '未达到'}九成覆盖要求。"
                  f"逐整数向上查，至少 {k90} 路有 {at:,} 微秒，再加一路仅有 {at-hist[str(k90)]:,} 微秒，"
                  f"九成时间的分界为 {total*9/10:,.1f} 微秒。","",
                  f"独立复算的达标率为 {s['pass_ratio']:.2%}，内窗长 {length['inner']/SECOND:.6f} 秒，"
                  f"引擎记录{'完整匹配' if s['matched_engine'] else '未完整匹配'}。正式验收还要求至少 95% 的计划到达达标、"
                  "内窗至少 600 秒、保守覆盖达到九成、稳态队列、发压有效并确认排空。"
                  f"归档显示{queue_text}，通过验收的档位为 `{archive['accepted_levels']}`。"
                  "这两项直接引自归档，本手算不重做队列认证。","",
                  "## 原始证据与复算","",
                  "脚本逐请求核对计分分母、WSL 时间、引擎 ITL 和 TPOT、各项达标判断，再核对窗内产出、"
                  "进展直方图及各档覆盖率。任一核对失败即报错。详细整数保存在 `walkthrough.json`。","",
                  f"- 到达清单为 `{data['source']['manifest']}`，SHA-256 为 `{s['manifest_sha256']}`。",
                  f"- WSL 原始记录在 `{data['source']['replay']}/client.jsonl`，边界采样在同目录的 `window-probes.jsonl`。",
                  f"- 服务端隔离记录在 `{data['source']['folder']}/tokens.jsonl`。同目录的 `per-request.jsonl` 和 `score.json` 用于核对。",
                  "","在 WSL 的交接包根目录运行。","", "```bash",
                  "~/moe-client/venv/bin/python -B eval/window_walkthrough.py "+
                  shlex.quote(data["source"]["folder"])+" --out /tmp/moe-window-check","```",""])
    return "\n".join(lines)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path,help="run directory, engine/ or assembled/")
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--tokenizer",type=Path,default=Path(os.environ.get("MOE_CLIENT_HOME",Path.home()/"moe-client"))/
                     "tokenizer/tokenizer.json")
    args=cli.parse_args()
    result=audit(args.run,args.tokenizer)
    report=walkthrough(result)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"walkthrough.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (args.out/"walkthrough.md").write_text(report,encoding="utf-8")
    print(f"Verified {result['recomputed']['planned']} arrivals, {result['calculation']['window_token_count']['estimate']} window tokens")
