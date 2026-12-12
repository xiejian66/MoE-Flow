"""Take a local progress snapshot using only run receipts and completion markers."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/"runs"
STATUS = ROOT/"report"/"当前进度.md"
PRIMARY = (("A1", "A2", "B"), ("A2", "B", "A1"), ("B", "A1", "A2"))
POLICIES = ("static", "backlog", "backlog", "static")


def data(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def journal(path, digest, phase, order):
    # Never count attempts as extra test windows. Skip an in-progress append.
    done, invalid = {}, 0
    if path.is_file():
        for line in path.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"):
                continue
            item = json.loads(line)
            key = (item["round"], item["label"])
            if (item["contract_sha256"] != digest or item["phase"] != phase or
                    not 1 <= key[0] <= len(order) or key[1] not in order[key[0]-1] or key in done):
                raise ValueError("unexpected or repeated formal result")
            if item.get("send_valid") and item.get("matched_engine"):
                done[key] = item["run_id"]
            else:
                invalid += 1
    return done, invalid


def paced_status(runs):
    paced = []
    for folder in sorted(runs.glob("S1-paced-diagnostic-[0-9][0-9]")):
        if not folder.is_dir():
            continue
        trial = int(folder.name[-2:])
        identity, complete = set(), []
        for i, name in enumerate(POLICIES, 1):
            path = runs/f"{folder.name}-g{i}-{name}"
            if not (path/"tunnel-after.json").is_file():
                continue
            for edge in ("before", "after"):
                identity.add(data(path/f"tunnel-{edge}.json").get("InvocationID"))
            staged = path/"staged-responses.jsonl"
            lines = staged.read_bytes().splitlines() if staged.is_file() else []
            complete.append(sum(json.loads(line).get("status") == "success" for line in lines))
        note = "待核验"
        if (folder/"admission-effect.json").is_file():
            note = "核验通过"
        elif len(identity) > 1 or None in identity or any(x != 96 for x in complete):
            note = "连接变化或缺失，不能入选"
        counts = "，每轮收全 " + "、".join(map(str, complete)) + " 条" if complete else ""
        paced.append(f"第 {trial} 组 {len(complete)}/4，{note}{counts}")
    return "。".join(paced) or "0/4"


def snapshot(runs):
    ts = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    closed = data(runs/"server-budget-1212/session-closed.json")
    marker = runs/".timing-active"
    try:
        path = Path(marker.read_text(encoding="utf8").strip())
        live = path.parent.name if path.name == "measure" else path.name
    except FileNotFoundError:
        live = ""
    receipt = runs/"frozen-01"/"contract.json"
    digest = hashlib.sha256(receipt.read_bytes()).hexdigest() if receipt.is_file() else ""
    contract = data(receipt)
    policy = contract.get("server_budget") or data(runs/"server-budget-1212/registration.json")
    controls = list(contract.get("simple_controls", ("A3", "A4", "A5", "B4")))
    order = [list(x) + controls for x in PRIMARY]
    challenge = contract.get("high_load_repeats", {}).get("order", [])
    tests = [("主负载", "primary", "paired", order, sum(map(len, order))),
             ("高负载", "challenge", "challenge", challenge, sum(map(len, challenge)) if digest else 17)]
    status = []
    recent, finished, planned, retries = [], 0, 0, 0
    for title, phase, directory, table, total in tests:
        path = runs/f"{directory}-{digest[:12]}"/"results.jsonl"
        done, invalid = journal(path, digest, phase, table) if digest else ({}, 0)
        recent.extend(done.values())
        finished += len(done)
        planned += total
        retries += invalid
        source = f"[尝试记录](../runs/{path.parent.name}/results.jsonl)" if digest and path.is_file() else (
            "时间用尽，未测" if closed else "等待测量记录")
        targets = total
        if policy:
            targets = 9 if phase=="primary" else 2
            source += f"，原计划 {total} 个"
        status.append(f"| {title}长窗 | {len(done)}/{targets} | {source} |")
    full = data(runs/f"supplementary-{digest[:12]}"/"results.json") if digest else {}
    nlabels = 4+len(controls)
    good_qa = sum(x["all_200_observed"] is True for x in full.get("layouts", {}).values())
    profiles = sum(len(x["selected"]) for x in full.get("layouts", {}).values())
    b4 = runs/f"transport-recheck-{digest[:12]}"/"attempts.json"
    choice = data(runs/"S2-ep6-compare-01/development-choice.json")
    mode = data(runs/"WSL-model-transport-01/choice.json")
    model = data(runs/"WSL-model-transport-01/summary.json")
    mirror = sum((runs/f"S2-main{n}-recheck-r7p5-pressure-01/engine/score.json").is_file()
                 for n in (64, 1024))
    pressure = runs/"S2-main-recheck-01/summary.json"
    extra = "已记录" if digest and b4.is_file() else "待运行"
    stage = paced_status(runs)
    if policy:
        nlabels = len(policy["quality_order"]) + ("A2" in full.get("layouts", {}))
        extra = "按缩时安排取消"
    headline = f"正式长窗已记录 **{finished}/{planned}**。"
    if policy:
        headline = f"正式主负载已记录 **{sum(x.startswith('formal-') for x in recent)}/9**。服务器截止北京时间 22:27。"
    link_result = mode.get("mode", "等待完整交叉结果")
    if policy and mode.get("reason") == "incomplete crossover":
        link_result = "两轮后停止，未满足切换条件，沿用普通隧道"
    current = f"本机计时标记为 `{live}`。" if live else "当前无计时标记。加载、检查、排空或回收时也会没有标记。"
    if closed:
        current = "[服务器实验已结束](../runs/server-budget-1212/session-closed.json)。[结论](最终结论.md) · [交互总览](结果总览.html)"
    coverage = []
    for label,layout in full.get("layouts",{}).items():
        q = data(runs/layout["quality"]/"full-summary.json")
        if q:
            h = q["by_split"]["holdout"]
            shape = q["complete_observations"]
            coverage.append(f"| {label} 留出问答 | {h['questions_with_generation_and_nll']}/{h['questions']} | "
                            f"全量 200 题中，自然回答 {shape['questions_with_generation']} 条，参考概率 {shape['questions_with_nll']} 条 |")
    recovery = data(runs/"server-budget-1212/quality-recheck-result.json")
    if recovery:
        x=data(runs/recovery["recovery"]/"full-summary.json")
        h=x["by_split"]["holdout"]
        coverage.append(f"| A0 独立复测留出问答 | {h['questions_with_generation_and_nll']}/{h['questions']} | "
                        f"全量两项齐全 {x['complete_observations']['questions_with_generation_and_nll']}/200，复测单列 |")
    lines = [
        "# 项目进度快照", "",
        f"北京时间 {ts}。{headline}{current}", "",
        "长窗按发送有效且引擎匹配的首个结果计数，用户端超时和性能失守仍保留。完成一个长窗不代表达到了持续 64 路的要求。", "",
        "| 工作 | 已记录 | 依据 |", "|---|---|---|",
        f"| 筛选最终组合 | {choice.get('chosen', '尚未选定')} | [独立验证](../runs/S2-ep6-compare-01/development-choice.json) |",
        f"| 网关定时分流 | {stage} | 每轮 96 条，静态、积压、积压、静态 |",
        f"| 真实模型链路对照 | {len(model.get('rounds', []))}/4 | {link_result} |",
        f"| 主组切块反序复查 | {mirror}/2 | {'按缩时安排取消' if policy else '已汇总' if pressure.is_file() else '每秒 7.5 条，各 450 条'} |",
        f"| 封存协议 | {digest[:12] or '待封存'} | 冻结后才生成正式输入 |",
        *status,
        f"| {'混合、突发' if policy else '低负载、混合、突发'} | {profiles}/{(nlabels-1)*(2 if policy else 3)} | 以每个布局的汇总记录为准 |",
        f"| 首次质量套件已回收 | {len(full.get('layouts',{}))}/{nlabels} | 其中 {good_qa} 套 200 题两项都齐全。[质量复核](质量复核.md) |",
        *coverage,
        f"| 四副本断连复查 | {extra} | 独立于正式长窗 |", "",
        f"长窗中另有 {retries} 次尝试因记录不完整或发送无效等原因未计入完成数。"
        "只有布局完成回收并登记结果才会增加相应的计数。", ""
    ]
    if policy:
        lines += ["[时间安排变更](../runs/server-budget-1212/registration.json)在留出测试前登记。原 38 个长窗单计分需 6 小时 33 分。"
                  "第一轮主负载后[优先留出质量时间](../runs/server-budget-1212/quality-reserve.json)，再按原次序续测。有时间才补每秒 7.5 条的 B 和 A2。未测项目单列。", ""]
    if recent:
        lines += ["最近完成的正式长窗", ""]
        lines += [f"- [{name}](../runs/{name}/assembled/score.json)" for name in recent[-3:]]
        lines.append("")
    lines += ["[执行记录](../runs/执行记录.md) · [单项优化证据](优化取舍.md) · [复算说明](reproduce.md)", "",
              "在项目根目录运行 `python report/progress.py --write` 更新这份本机快照。"]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    report = snapshot(RUNS)
    if args.write:
        tmp = STATUS.with_suffix(".tmp")
        tmp.write_text(report, encoding="utf8")
        tmp.replace(STATUS)
    print(report)
