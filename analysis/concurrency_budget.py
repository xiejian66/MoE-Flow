"""Check how much distinct live decode time the recorded requests can supply."""
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
RECENT = 100_000
CAP = 256
MIN_WINDOW = 600
LEVELS = (64, 128, 256)


def live_time(times, end, left=None, right=None):
    """Union of a request's non-initial token intervals, cut at its end."""
    if len(times) > CAP or any(b < a for a, b in zip(times, times[1:])) or (times and times[-1] > end):
        raise ValueError("inconsistent token trail")
    # Each interval can be cut off at the next token: the next interval covers
    # everything after that boundary. Simultaneous commits cannot count twice.
    total = 0
    for i, t in enumerate(times[1:], 1):
        next_t = times[i + 1] if i + 1 < len(times) else end
        a = t if left is None else max(t, left)
        b = min(t + RECENT, next_t, end if right is None else min(end, right))
        total += max(0, b - a)
    return total


def bounds(k, entered, seconds=MIN_WINDOW):
    # 90% of a valid window must contain at least k distinct, live decoders.
    per = (CAP - 1) * RECENT / 1e6
    return math.ceil(.9 * seconds * k / per), min(1., entered * per / (seconds * k))


def rows(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def keyed(file):
    result = {}
    with file.open(encoding="utf8") as f:
        for line in f:
            record = json.loads(line)
            name = record["request_id"]
            if name in result:
                raise ValueError("duplicate request in " + file.name)
            result[name] = record
    return result


def measure(name, stage, variant, rate, sha):
    raw = ROOT / "runs" / name / ("engine" if stage == "dev" else "assembled")
    src = raw / "score.json"
    data = json.loads(src.read_bytes())
    tokens = keyed(raw / "tokens.jsonl")
    routes = keyed(raw / "routes.jsonl")
    if (tokens.keys() != routes.keys() or len(tokens) != data["route_count"]
            or sha != data["manifest_sha256"] or not data["matched_engine"] or not data["send_valid"]):
        raise ValueError("cannot reconcile " + name)
    a, b = data["server_start_us"], data["server_stop_us"]
    progress = data["progress"]
    if not (b-a == progress["window_us"] > 0 and progress["progress_interval_us"] == RECENT):
        raise ValueError("unknown observation interval")
    observed = all_time = 0
    for token in tokens.values():
        t, e = token["token_times_us"], token["server_end_us"]
        observed += live_time(t, e, a, b)
        all_time += live_time(t, e)
    counts = {int(k): v for k, v in progress["duration_us_by_progressing_count"].items()}
    if (sum(counts.values()) != b-a or observed != sum(k*v for k, v in counts.items())
            or not math.isclose(observed/(b-a), progress["mean_progressing"], abs_tol=1e-9)
            or not observed <= all_time <= len(tokens)*(CAP-1)*RECENT):
        raise ValueError("token intervals and progress histogram disagree")
    row = dict(run_id=name, stage=stage, variant=variant, offered_rps=rate, planned=data["planned"],
               complete=data["success"], timely=data["passes"], all_routes_including_warmup=len(tokens),
               window_s=(b-a)/1e6, live_request_s=observed/1e6, all_live_request_s=all_time/1e6,
               mean=observed/(b-a), peak=progress["peak_progressing"], zero=counts.get(0,0)/(b-a),
               source=src.relative_to(ROOT).as_posix())
    for k in LEVELS:
        frac = sum(v for n, v in counts.items() if n >= k)/(b-a)
        if not math.isclose(frac, progress["fraction_at_or_above"][str(k)]) or k*frac > row["mean"]+1e-9:
            raise ValueError("invalid concurrency fraction")
        row[f"estimated_fraction_{k}"] = frac
        if stage != "dev":
            row[f"entry_cap_{k}"] = bounds(k, len(tokens))[1]
            row[f"token_cap_{k}"] = min(1., all_time/(1e6*MIN_WINDOW*k))
        else:
            row[f"entry_cap_{k}"] = row[f"token_cap_{k}"] = ""
    return row


def collect():
    pairs = [r for r in rows(REPORT/"optimization-effects.csv")
             if r["scope"] == "development" and r["change"] == "S1 vs A2" and float(r["window_s"]) == 60]
    found = []
    if sorted(int(r["planned"]) for r in pairs) != [150, 300, 450, 600]:
        raise ValueError("unexpected short-window comparison")
    for r in sorted(pairs, key=lambda x: int(x["planned"])):
        for col, label in (("parent","A2"), ("child","S1")):
            found.append(measure(r[col], "dev", label, int(r["planned"])/60, r["manifest_sha256"]))
    for r in rows(REPORT/"frozen-schedule.csv"):
        if r["phase"] in ("primary", "challenge") and r["selected_run_id"]:
            found.append(measure(r["selected_run_id"], "R"+r["round"], r["variant"],
                                 float(r["offered_rps"]), r["manifest_sha256"]))
    return found


def render(found):
    lines = ["# 每秒多少条请求才能看见持续 64 路", "",
             "每秒发多少条、多少条还在等、多少条正在出字，是三件事。下面只看服务端已提交的非首 token。"
             "同一请求在 100 毫秒内连续出字，只记一条活跃流。请求结束后立刻停止计时。"
             "例如一条流在第 10、40、70 毫秒提交三个 token，第 130 毫秒结束。"
             "第一枚不算，两枚后续 token 共同覆盖第 40 至 130 毫秒，只贡献 90 毫秒。", "",
             "## 一道可以手算的必要条件", "",
             "将所有请求各自覆盖的秒数相加，单位为请求·秒。要让 64 路至少覆盖 600 秒中的 90%，"
             "至少需要 64 × 600 × 0.9 = 34,560 请求·秒，即平均至少 57.6 路。"
             "每条固定输出 256 个 token，即使 255 枚后续 token 的覆盖完全不重叠，最多只贡献 25.5 请求·秒。"
             "实际出字越密，区间重叠越多，相同到达率下可能同时服务的人越少。", "",
             "| 目标 | 600 秒内至少涉及的不同请求 | 长期稳态必要到达率（条/秒） |",
             "|---:|---:|---:|"]
    for k in LEVELS:
        lines.append(f"| {k} | {bounds(k,0)[0]:,} | {k*.9/25.5:.3f} |")
    lines += ["", "到达率取长期平均，假设没有先前积压在持续释放、没有失败，每条都用满理论上限。"
              "开环 2.5 条/秒要支撑 64 路，平均每条需贡献 23.04 请求·秒。若每条只贡献 5 秒，则稳态平均只有 12.5 路。"
              "因此同一到达率适合比时延，测容量还要逐档加压。2.5 条/秒的正式计划合计 1,650 条含预热，"
              "即使全部进入网关，也不足以验收 128 路或 256 路。", "",
              "## 开发短窗直接数到了多少路", "",
              "七卡与六加二各用同一份计划，计分 60 秒。峰值是瞬时最高值。覆盖率按实际持续微秒数加权。"
              "表中最后一列仍以 WSL 达标请求计，便于检查提高负载后是否还流畅。", "",
              "| 每秒计划 | 布局 | 平均路数 | 峰值 | ≥64 路 | ≥128 路 | ≥256 路 | 达标 / 计划 |",
              "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in found:
        if r["stage"] == "dev":
            lines.append(f"| {r['offered_rps']:g} | [{r['variant']}](../{r['source']}) | {r['mean']:.2f} | "
                         f"{r['peak']} | {r['estimated_fraction_64']:.2%} | {r['estimated_fraction_128']:.2%} | "
                         f"{r['estimated_fraction_256']:.2%} | {r['timely']} / {r['planned']} |")
    lines += ["", "## 正式长窗为什么没有通过", "",
              "“按入场数最多”给所有已选组请求每条 25.5 秒。“按实际出字最多”用这些请求的全部 token 轨迹，"
              "将每条流重叠的时间合并。两项都额外算入全部预热、排空和中断请求，并将分母放宽到最短合法窗 600 秒。"
              "这样即使改变两机时钟对齐位置，给定已记录的请求集合，任何有效窗口也无法突破这个上限。"
              "它描述本次记录，无法推断网络畅通时硬件的能力。", "",
              "| 轮次 | 入场含预热 | 按入场数最多覆盖 64 路 | 按实际出字最多 | 对齐估计覆盖 | 对齐估计平均路数 | 峰值 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in found:
        if r["stage"] != "dev":
            lines.append(f"| [{r['stage']} · {r['variant']}](../{r['source']}) | {r['all_routes_including_warmup']} | "
                         f"{r['entry_cap_64']:.2%} | {r['token_cap_64']:.2%} | {r['estimated_fraction_64']:.2%} | "
                         f"{r['mean']:.2f} | {r['peak']} |")
    lines += ["", "这些上限只用于解释必要条件。正式通过还要检查时钟误差下的覆盖下界、队列、持续时间和用户时延。"
              "按请求独立算出的活跃时间总和已与原计分器按并发路数累计的结果逐微秒核对。", "",
              "[详细数据](concurrency-budget.csv) · [入场统计](实际入场.md) · [正式验收](acceptance.md) · "
              "[原始计数器](../moe-ep-topology-study/high-concurrency/measure_decode_progress.py) · "
              "[离线复算](../analysis/concurrency_budget.py)"]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    data = collect()
    with (REPORT/"concurrency-budget.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    (REPORT/"并发与到达率.md").write_text(render(data), encoding="utf8")
    print(len(data), "progress histograms independently verified")
