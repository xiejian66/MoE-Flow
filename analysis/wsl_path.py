"""Connect local socket samples, tunnel logs and the two model transport attempts."""
from collections import Counter
import csv
import json
from pathlib import Path
from tunnel_incidents import ROOT, clock

RUNS = ROOT/"runs"
OUT = ROOT/"report"


def lines(p):
    return [json.loads(b) for b in p.read_bytes().splitlines()]


def history():
    d = RUNS/"WSL-transport-events-01"
    samples = lines(d/"development-tcp.jsonl")
    journal = json.loads((d/"events.json").read_bytes())
    t0, t1 = (samples[i]["wall_us"] for i in (0,-1))
    if not (journal["start_us"]<=t0<t1<=journal["stop_us"]):
        raise ValueError("the journal does not cover this sample")
    events = [x for x in journal["events"] if t0<=x["us"]<=t1 and x["kind"]!="restart"]
    rows = []
    for event in events:
        stamp = event["us"]
        previous = [x for x in samples if 0 <= stamp-x["wall_us"] <= 12_000_000 and "windows" in x]
        s = previous[-1] if previous else {}
        part = s.get("windows",{})
        rows.append(dict(local_time=clock(stamp),kind=event["kind"],prior_marker=s.get("run"),
                         prior_sample_ms=(stamp-s["wall_us"])/1000 if s else None,
                         since_receive_ms=part.get("lastrcv"),send_q=part.get("send_q"),recv_q=part.get("recv_q")))
    header = ["local_time","kind","prior_marker","prior_sample_ms","since_receive_ms","send_q","recv_q"]
    with (OUT/"local-tcp-incidents.csv").open("w",encoding="utf8",newline="") as file:
        w = csv.DictWriter(file,fieldnames=header,lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    win = [x["windows"] for x in samples if "windows" in x]
    retrans = sum("total_retrans" in x or "bytes_retrans" in x for x in win)
    types = Counter(e["kind"] for e in events)
    return (f"北京时间 {clock(t0)[11:19]} 到 {clock(t1)[11:19]}，采样 {len(samples)} 次。"
            f"其中 {len(win)} 次能定位项目在 WSL 一侧连向 Windows 转发端口的套接字。"
            f"这一段的最大接收队列为 {max(x['recv_q'] for x in win):,} 字节，最大发送队列为 {max(x['send_q'] for x in win):,} 字节。"
            f"重传字段出现在 {retrans} 个样本中，未打印的字段按缺失处理。"
            f"同时段主隧道日志有 {types['pipe']} 次 Broken pipe、{types['keepalive_timeout']} 次保活超时、"
            f"{types['reset']} 次对端重置。")


def measured(prefix, label):
    engine = RUNS/"WSL-model-transport-01"/prefix/"engine"
    routes = {r["request_id"] for r in lines(engine/"routes.jsonl")}
    planned = lines(engine/"per-request.jsonl")
    finished = [r for r in planned if r["token_record"] and r["tokens"]==256]
    n = sum(r["request_id"] in routes for r in planned)
    if len({x["request_id"] for x in planned}) != 450 or len(planned)!=450 or len(finished)>n:
        raise ValueError("inconsistent transport logs")
    return (f"| [{label}](../runs/WSL-model-transport-01/{prefix}/engine/score.json) | 450 | {n} | "
            f"{len(finished)} | {sum(r['status']=='success' for r in planned)} |")


def long_windows():
    file=OUT/"gateway-delivery.csv"
    if not file.is_file():
        return []
    with file.open(encoding="utf-8-sig") as stream:
        rows=[r for r in csv.DictReader(stream) if r["phase"] in {"primary","challenge"}
              and r["selected"]=="True"]
    if not rows:
        return []
    text=["## 网关到 WSL 的出字间隔变化","",
          "对同一条流在网关和 WSL 观察到的相同内容块分别计时。每条先取相邻块间隔的 P95，再与项目的 100 毫秒目标比较。"
          "“仅 WSL 超线”表示在网关通过，到客户端已超线。“仅网关超线”是反向变化，回传合并或赶上前一块都可能缩短可见间隔。"
          "这里不检查首字，也不把未收全的请求混入已观测间隔。","",
          "| 正式窗 | 可配对 / 计划 | 两端都通过 | 仅 WSL 超线 | 仅网关超线 | 两端都超线 | 网关 → WSL 的间隔 P95（毫秒） |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        counts=[int(r[k]) for k in ("both_within_100ms","wsl_only_over_100ms","gateway_only_over_100ms","both_over_100ms")]
        if (sum(counts)!=int(r["paired"]) or int(r["paired"])>int(r["planned"]) or
                r["send_valid"]!="True" or r["matched_engine"]!="True"):
            raise ValueError("invalid matched gateway observation")
        def ms(name):
            v=r[name+"_p95_of_p95_us"]
            return f"{int(v)/1000:.3f}" if v else "—"
        text.append(f"| [R{r['round']} · {r['variant']}](../{r['source']}) | {r['paired']} / {r['planned']} | "
                    +" | ".join(map(str,counts))+f" | {ms('gateway')} → {ms('wsl')} |")
    return [*text,"","两端时间差涵盖网关写出、SSH 和网络传输、客户端读取和调度，无法仅凭该差值估算 WSL 的单独开销。"
            "某轮如果只对齐了少量请求，这几列只描述那部分流。[原始四格计数](gateway-delivery.csv) · "
            "[从计划到收全](实际入场.md) · [含首字的分段计分](formal-stages/delivery-stages.md)",""]


def main():
    choice = json.loads((RUNS/"WSL-model-transport-01/choice.json").read_bytes())
    if choice["mode"]!="plain" or choice["route"]!="socks" or choice["reason"]!="incomplete crossover":
        raise ValueError("unexpected transport selection")
    with (RUNS/"WSL-transport-pair-01/summary.csv").open(encoding="utf-8-sig") as f:
        waves = list(csv.DictReader(f))
    if [r["side"] for r in waves]!=["plain","compressed","compressed","plain"]:
        raise ValueError("wrong synthetic sequence")
    table = []
    for wi, r in enumerate(waves,1):
        side = "普通" if r["side"]=="plain" else "压缩"
        table.append(f"| {wi} {side} | {r['ok']}/64 | {int(r['server_p95_of_p95_us'])/1000:.2f} | "
                     f"{int(r['wsl_p95_of_p95_us'])/1000:.2f} | {r['wsl_only_gt100ms']} |")
    paragraphs = [
        "# WSL 没有收全时，能定位到哪一步", "",
        "一条回答需要先到网关，再由引擎生成、经过网关写出，最后在 WSL 正常结束。只看到客户端失败，无法判断服务器有没有完成。"
        "测试中多个流共用同一条 SSH 连接，中断一次会影响多条正在返回的回答，连接恢复前的新请求也可能进不了网关。", "",
        "例如[四副本每秒 10 条开发窗](../runs/B4-static-raw-k256-pressure-01/engine/transport-audit.json)中，"
        "计划的 600 条里有 540 条没有网关记录。其余 60 条引擎完成了指定长度，只有 3 条在 WSL 收全。"
        "另一次[网关定时放行的静态分流](分流与链路.md)全部 96 条都完成了推理，WSL 只收全 75 条。"
        "这些请求和完整返回但首字慢、出字慢的请求分开记录。", "",
        "## 不调用模型，能看到多大波动", "",
        "网关同时推送 64 条模拟流，每条 100 个中文消息，目标间隔 25 毫秒。两端分别计时，先对每条流取 P95 再跨流取 P95。"
        "末列按同一流同序号消息配对，单位是间隔个数，每轮共 6,336 个间隔。", "",
        "| 顺序与 SSH 模式 | 完整流 | 网关间隔 ms | WSL 间隔 ms | 仅 WSL 超过 100 ms |",
        "|---|---:|---:|---:|---:|",*table,"",
        "[合成流原始记录](../runs/WSL-transport-pair-01/evidence.md)显示，即便网关发送很均匀，回程和客户端看到的间隔也可能大幅变化。"
        "更早的[路径试验](../runs/WSL-route-01/summary.json)中两次直连均未就绪，不能给直连排优劣。", "",
        "## 换成真实模型，压缩能解决吗", "",
        "每秒 7.5 条，预热 30 秒后计 60 秒。下表只按计分请求编号核对，排除 225 条预热请求。", "",
        "| SSH | 计划 | 有网关选组记录 | 引擎记录 256 个 token | WSL 收全 |",
        "|---|---:|---:|---:|---:|", measured("01-plain","普通"), measured("02-compressed","压缩"), "",
        "[两次实机尝试](../runs/WSL-model-transport-01/summary.json)中，普通隧道中断，压缩隧道保持连接但出现大批客户端超时。"
        "根据[切换条件](../runs/WSL-model-transport-protocol/registration.json)，压缩两次都要完整返回。"
        "第一对已经排除晋级，因服务器时间缩短而停止后两次测量。第三轮只做了开始前的状态读取。"
        "[所有正式布局](../runs/WSL-model-transport-01/choice.json)统一采用普通 SSH 和原有 SOCKS 转发。", "",
        *long_windows(),
        "## 本机证据的边界", "",history(),"",
        "主连接的定期采样间隔约 4 秒，无法覆盖 Windows 到远端的整段路径。另开的私有诊断连接独立计数。"
        "主连接在空闲时也会重连，同一时间的任务标记只作定位。现有数据不足以把根因归给 WSL、Windows 转发、外网、远端 SSH 或显卡中的某一个。", "",
        "[本机套接字原始计数](../runs/WSL-transport-events-01/development-tcp.jsonl) · [中断前采样](local-tcp-incidents.csv) · "
        "[正式及开发回放的异常时间](tunnel-incidents.md) · [计分口径](reproduce.md)", "",
        "在项目根目录运行 `python analysis/wsl_path.py` 可从项目记录重建本页。"
    ]
    (OUT/"WSL链路.md").write_text("\n".join(paragraphs)+"\n",encoding="utf8")
    print(paragraphs[-5])


if __name__=="__main__":
    main()
