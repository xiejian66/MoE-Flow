"""Explain each steady-state decision from the sealed schedule and per-request records."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEVELS = (8, 16, 32, 64, 128, 256)
REASONS = dict(duration="有效窗长度", delay="WSL 时延", queue="队列稳定性",
               drain="排空", progress="真实出字覆盖")


def explain(s, requests):
    n = s["planned"]
    if n <= 0 or len(requests) != n or len({r["request_id"] for r in requests}) != n:
        raise ValueError("the planned denominator or unique ID count changed")
    if not (s["send_valid"] and s["matched_engine"] and s["workload"] == "formal"):
        raise ValueError("expected the selected, aligned formal timing")
    reasons = dict(incomplete=0, first_only=0, interval_only=0, both=0, passed=0)
    for r in requests:
        first = r["ttft_us"] is not None and r["ttft_us"] <= (2 if r["input_tokens"] <= 2048 else 8)*10**6
        gap = r["client_chunk_p95_us"]
        timely = gap <= 100000 if gap is not None else r["single"]
        if r["status"] != "success":
            reason = "incomplete"
        elif first:
            reason = "passed" if timely else "interval_only"
        else:
            reason = "first_only" if timely else "both"
        if (reason == "passed") != r["passes"]:
            raise ValueError(f"per-request classification mismatch for {r['request_id']}")
        reasons[reason] += 1
    if (reasons["passed"] != s["passes"] or reasons["incomplete"] != n-s["success"]
            or s["pass_ratio"] != s["passes"]/n):
        raise ValueError("arrival-level counts do not reproduce the score")
    need = (95*n + 99)//100
    info = dict(planned=n, **reasons, required=need, shortfall=max(0, need-reasons["passed"]),
                pass_fraction=s["pass_ratio"], goodput_rps=s["goodput_rps"],
                min_window_s=s["server_window_duration_bounds_s"][0],
                queue_estimated=s["queue"]["stable"], queue_certified=s["queue_edge_bounds"]["certified_stable"],
                drain_confirmed=s["drain_confirmed"])
    gates = dict(duration=s["window_duration_s"] >= 600 and info["min_window_s"] >= 600,
                 delay=not info["shortfall"], queue=bool(info["queue_estimated"] and info["queue_certified"]),
                 drain=bool(info["drain_confirmed"]))
    corners = s.get("queue_clock_corners", [])
    if corners:
        if len(corners) != 4:
            raise ValueError("incomplete queue clock corner set")
        gates["queue"] &= all(bool(row["queue"]["stable"]) for row in corners)
    levels=[]
    for k in LEVELS:
        mid = s["progress"]["fraction_at_or_above"][str(k)]
        lower = s["guaranteed_coverage_lower_bound"][str(k)]
        if not 0 <= lower <= mid+1e-10 or mid > 1:
            raise ValueError(f"invalid coverage bounds at K={k}")
        info[f"est_{k}"] = mid
        info[f"lower_{k}"] = lower
        checks = dict(gates, progress=lower >= 0.9 and mid >= 0.9)
        info[f"failed_{k}"] = ",".join(reason for reason, ok in checks.items() if not ok)
        if all(checks.values()):
            levels.append(k)
    if levels != s["accepted_levels"] or (levels and not corners):
        raise ValueError("gate reconstruction does not match accepted levels")
    info["accepted"] = ",".join(map(str,levels))
    return info


def expected_slots(contract, digest):
    slots={}
    labels = [*contract["variants"], *contract["simple_controls"]]
    for phase, items, layouts in (("primary",contract["manifests"],labels),
                                  ("challenge",contract["challenge_manifests"],["A2","B"])):
        for i, item in enumerate(items,1):
            order=contract.get("high_load_repeats",{}).get("order")
            for label in (order[i-1] if phase=="challenge" and order else layouts):
                slots[(phase, i, label)] = dict(phase=phase, round=i, variant=label,
                    offered_rps=item["offered_rps"], manifest_sha256=item["sha256"], contract_sha256=digest)
    return slots


def collect(contract_path, schedule):
    raw=contract_path.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    contract=json.loads(raw)
    expected=expected_slots(contract, digest)
    observed={}
    for r in schedule:
        if r["contract_sha256"] != digest or r["profile"] != "steady-decode":
            continue
        key=(r["phase"], int(r["round"]), r["variant"])
        if key not in expected or key in observed or r["manifest_sha256"] != expected[key]["manifest_sha256"]:
            raise ValueError(f"wrong or duplicate slot {key}")
        observed[key]=r
    if observed.keys() != expected.keys():
        raise ValueError("schedule misses one or more registered windows")
    for key, meta in expected.items():
        item=observed[key]
        if item["status"] != "selected":
            continue
        rid=item["selected_run_id"]
        tag = "formal" if key[0]=="primary" else "challenge"
        prefix=f"{tag}-{digest[:8]}-r{key[1]}-{key[2]}-t"
        if not rid.startswith(prefix) or not rid[len(prefix):].isdigit():
            raise ValueError(f"unexpected attempt ID {rid}")
        d=contract_path.parent.parent/rid
        layout=json.loads((d/"layout.json").read_bytes())
        variant={**contract["variants"], **contract["simple_controls"]}[key[2]]
        if layout != dict(variant,run_id=rid,contract_sha256=digest):
            raise ValueError(f"deployed variant does not reproduce the contract for {rid}")
        path=d/"assembled/score.json"
        s=json.loads(path.read_bytes())
        if (s["client_run_id"] != rid or s["manifest_sha256"] != meta["manifest_sha256"]
                or s["window_start_s"] != contract["start_s"] or s["window_duration_s"] != contract["duration_s"]
                or s["lag_limit_ms"] != contract["lag_limit_ms"]
                or s["planned"] != meta["offered_rps"] * contract["duration_s"]):
            raise ValueError(f"unexpected steady window {rid}")
        requests=[json.loads(b) for b in (path.parent/"per-request.jsonl").read_bytes().splitlines()]
        yield dict(**meta,run_id=rid,attempts=int(item["attempts"]),**explain(s,requests),
                   source=path.relative_to(ROOT).as_posix())


def render(rows,total):
    text=["# 哪些窗口达到了持续并发要求", "",
          f"登记的 {total} 个长窗中，已有 {len(rows)} 个可按原规则验收。每行对应一个独立窗口，达标数以 WSL 收到内容的时刻计算。"
          "补发前的失败另见[全部尝试](frozen-attempts.csv)。", "",
          "请求同时满足首字和流内 P95 间隔才计入达标数。首字上限按输入长度分为 2 秒与 8 秒，间隔上限 100 毫秒。"
          "每窗至少 95% 计划到达满足目标，未收全的请求也计入分母。", "",
          "持续 K 路要求至少九成时间有 K 路不同的未完成请求在最近 100 毫秒内提交过非首 token。"
          "表内先列时钟对齐的估计覆盖率，再列考虑时钟误差的保守下界。验收还核对至少 600 秒的有效窗长、队列稳定和排空。"
          "时钟误差只影响服务器窗口边界，WSL 上的首字与间隔使用本机时钟。", "",
          "| 负载（条/秒） | 轮次与方案 | 达标 / 计划 | 至少还需达标 | 64 路估计 / 下界 | 128 路下界 | 256 路下界 | 最高通过档 | 64 路未满足项 |",
          "|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        why="、".join(REASONS[part] for part in r["failed_64"].split(",") if part)
        best=r["accepted"].split(",")[-1] or "无"
        text.append(f"| {r['offered_rps']:g} | [R{r['round']} · {r['variant']}](../{r['source']}) | "
                    f"{r['passed']} / {r['planned']} | {r['shortfall']} | {r['est_64']:.2%} / {r['lower_64']:.2%} | "
                    f"{r['lower_128']:.2%} | {r['lower_256']:.2%} | {best} | {why or '通过'} |")
    text.extend(["", "最高通过档只指本轮已登记的并发档位。接近 90% 或 95% 的数字先按原始精度判定，再四舍五入展示。"
                 "“至少还需达标”只计算请求数缺口，填补这项缺口后仍须满足其他条件。"
                 "逐轮失败类别、各档下界和原始路径见[复算表](acceptance.csv)。质量另按文档配对。"])
    return "\n".join(text)+"\n"


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--contract", type=Path, default=ROOT/"runs/frozen-01/contract.json")
    cli.add_argument("--report", type=Path, default=ROOT/"report")
    cli.add_argument("--require-complete",action="store_true")
    a=cli.parse_args()
    contract=a.contract.resolve()
    with (a.report/"frozen-schedule.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(collect(contract,csv.DictReader(f)))
    total=len(expected_slots(json.loads(contract.read_bytes()),""))
    if not rows or (a.require_complete and len(rows) != total):
        raise ValueError(f"insufficient long windows: {len(rows)}/{total}")
    with (a.report/"acceptance.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (a.report/"acceptance.md").write_text(render(rows,total),encoding="utf8")
    print(f"{len(rows)}/{total} selected formal windows reconciled")


if __name__=="__main__":
    main()
