"""Join the Arbor hypotheses, recovered WSL replays, command records and GPU sample spans."""
import csv
import json
from collections import defaultdict
from pathlib import Path

from gpu_budget import reservation

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/"runs"
REPORT=ROOT/"report"
ARBOR=RUNS/".arbor"
NODES={"HW0":"n4","A0":"n7","A1":"n7","A2":"n1 n4","A3":"n1","A4":"n1","A5":"n8",
       "C0":"n2 n5 n9","C1":"n2 n5 n9","C2":"n2 n5 n9","C3":"n2 n5 n9","C4":"n2 n9",
       "S1":"n3 n12","S2":"n10","S3":"n11","S1+S3":"n11","B4":"n14","Q1":"n19",
       "K0":"n13","K1":"n13","B":"n18","R0":"n20"}


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def table(path,records):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(records[0]))
        out.writeheader()
        out.writerows(records)


def path_for(name):
    directory=RUNS/name
    for prefix in ("","replay","measure/replay"):
        path=directory/prefix/"client-meta.json"
        if path.is_file():
            return path.relative_to(ROOT).as_posix()
    return ""


def main():
    services=[reservation(p.parent) for p in sorted(RUNS.glob("*/gpus.csv"))
              if (p.parent/"serve.log").is_file() and p.stat().st_size]
    services.sort(key=lambda r:r["service_launch_utc"])
    table(ARBOR/"allocated-card-minutes.csv",services)
    changes=read(REPORT/"per-change.csv")
    owner={}
    for r in changes:
        for rid in r["e2e_run_ids"].split():
            owner.setdefault(rid,r["id"])
    tree=json.loads((ARBOR/"tree.json").read_bytes())["nodes"]
    scores={r["run_id"]:r for r in read(REPORT/"overall.csv")}
    costs=read(ARBOR/"replay-card-minutes.csv")
    by_run={r["run"]:r for r in costs}
    if len(costs)!=len(by_run):
        raise ValueError("ambiguous replay IDs")
    records=[]
    for rid in sorted(set(by_run)|set(scores)):
        row=scores.get(rid,{})
        cost=by_run.get(rid,{})
        source=row.get("source") or "runs/"+cost["score"]
        score=json.loads((ROOT/source).read_bytes())
        if score.get("client_run_id",Path(source).parent.name)!=rid:
            raise ValueError(f"score mismatch: {rid}")
        group=owner.get(rid,"diagnostic")
        nodes=NODES.get(group,"")
        if rid.startswith("S2-main"):
            nodes="n15"
        if row.get("phase"):
            group=row["phase"]+" / "+row["variant"]
            nodes="n18"
        if any(n not in tree for n in nodes.split()):
            raise ValueError(f"unknown Arbor branch: {nodes}")
        engines=cost.get("engines","").split()
        cmdfiles=[f"runs/{tag}/command.txt" for tag in engines if (RUNS/tag/"command.txt").is_file()]
        manifests=[f"runs/{tag}/manifest.sha256" for tag in engines if (RUNS/tag/"manifest.sha256").is_file()]
        records.append(dict(run_id=rid,scope=group,nodes=nodes,workload=score.get("workload"),
            selected=row.get("selected",""),planned=score["planned"],passes=score["passes"],
            send_valid=score["send_valid"],matched_engine=score.get("matched_engine"),
            goodput_rps=score["goodput_rps"],window_s=score["window_duration_s"],
            elapsed_s=cost.get("elapsed_s"),physical_cards=cost.get("physical_cards"),
            assigned_card_minutes=cost.get("assigned_card_minutes"),
            whole_machine_card_minutes=cost.get("whole_machine_card_minutes"),
            client_command=path_for(rid),server_commands=" ".join(cmdfiles),
            server_manifests=" ".join(manifests),score=source))
    table(REPORT/"experiment-ledger.csv",records)
    groups=defaultdict(list)
    for r in records:
        groups[r["scope"]].append(r)
    total=sum(r["launch_to_last_sample_card_minutes"] for r in services)
    observed=sum(r["observed_allocated_card_minutes"] for r in services)
    overlap=sum(int(a["stop_server_us"])>int(b["start_server_us"]) for a,b in zip(costs,costs[1:]))
    counted=sum(float(r["assigned_card_minutes"]) for r in costs)
    machine=sum(float(r["whole_machine_card_minutes"]) for r in costs)
    lines=["# 实际实验成本与分支证据","",
        f"已采到 {len(services)} 个推理进程组的物理卡记录。从服务启动到最后一次显存采样合计 **{total:,.1f} 卡分钟**。"
        f"只取每张卡首尾采样之间的时间合计 {observed:,.1f} 卡分钟。"
        "卡分钟表示分配卡数乘以分钟数。其间包括启动、预热、空闲和等待，原始采样不能给出完整租赁账单或 GPU 实际忙时。","",
        f"在有两端对时探针和部署卡号的 {len(costs)} 轮回放中，按实际分配卡数计 {counted:,.1f} 卡分钟。"
        f"若为这些回放整机保留八卡，则计 {machine:,.1f} 卡分钟。按服务器时钟排序有 {overlap} 对相邻记录时间重叠。"
        "这一视角与上面的进程组驻留有重叠，不能相加。"
        "单独的算子实验、问答质量评测、预发诊断和缺少双探针的早期运行不由回放表估算。","",
        "## 有计时证据的回放","",
        "按运行 ID 去重。诊断包括预检、断连重测等未列入正式成绩的调用。未能计费的条目保留空值。"
        "开发分数有请求达标率、有效吞吐等不同单位，只在相同指标和到达清单下比较。","",
        "| 分组 | 关联节点 | 有计时 / 全部 | 分配卡分钟 | 整机卡分钟 |",
        "|---|---|---:|---:|---:|"]
    for name,items in sorted(groups.items()):
        hits=[r for r in items if r["assigned_card_minutes"] is not None]
        nodes=sorted({n for r in items for n in r["nodes"].split()},key=lambda k:int(k[1:]))
        actual=sum(float(r["assigned_card_minutes"]) for r in hits)
        full=sum(float(r["whole_machine_card_minutes"]) for r in hits)
        values=f"{actual:.2f} | {full:.2f}" if hits else "— | —"
        lines.append(f"| {name} | {'、'.join(nodes) or '单独诊断'} | {len(hits)} / {len(items)} | {values} |")
    lines.extend(["","[逐轮命令和分数](experiment-ledger.csv) · [服务进程组](../runs/.arbor/allocated-card-minutes.csv) · "
                  "[计时探针](../runs/.arbor/replay-card-minutes.csv) · [缺失项](../runs/.arbor/replay-card-minutes.unresolved.csv) · "
                  "[假设和证据](../runs/.arbor/tree.json) · [规则修订的反例](../runs/R0-prefreeze-01/outcome.md)","",
                  "项目没有将两套搜索方法从同一起点各运行相同 GPU 分钟，无法据此声称 Arbor 节省预算。"
                  "上表可用于核对已发生的成本。分支 n19 和 n20 是对既有量化与规则记录的追补。","",
                  "从交接包根目录复算。先更新总表，再运行以下命令。","",
                  "```bash","python -B analysis/replay_cost.py runs --out runs/.arbor/replay-card-minutes.csv",
                  "python -B analysis/experiment_ledger.py","```",""])
    (REPORT/"experiment-cost.md").write_text("\n".join(lines),encoding="utf8")
    print(f"{len(services)} deployments, {len(costs)} timed replays, {len(records)} rows")


if __name__=="__main__":
    main()
