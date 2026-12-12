"""Audit four completed, open-loop prefill interventions without crossing clocks."""
import csv
import json
from statistics import median

from injection import ROOT, RUNS, evaluate, index, load, percentile, read_inputs


CELLS = [(cap, kind) for cap in (1024, 64) for kind in ("short", "long")]
NAMES = [f"{cap}_{kind}" for cap, kind in CELLS]


def group(replicas):
    if len(replicas) != 4 or set(replicas) - {"main", "aux"}:
        raise ValueError("expected four EP6+PP2 classifications")
    return replicas[0] if len(set(replicas)) == 1 else "changed"


def matched(rows):
    """Require a measured gap in every cell. One row per original background ID."""
    if len(rows) != 4:
        raise ValueError("missing factorial cell")
    sets = [{rid for rid, s in item.items() if s["gaps"]} for item in rows]
    for rid in sorted(set.intersection(*sets)):
        replicas = [item[rid]["replica"] for item in rows]
        gaps = [item[rid]["max_gap_us"] for item in rows]
        if any(g is None or g < 0 for g in gaps):
            raise ValueError("missing or invalid gap")
        high, low = gaps[1] - gaps[0], gaps[3] - gaps[2]
        yield dict(request_id=rid, group=group(replicas),
                   **{f"route_{k}":r for k, r in zip(NAMES, replicas)},
                   **{f"max_gap_us_{k}":g for k, g in zip(NAMES, gaps)},
                   long_minus_short_us_1024=high, long_minus_short_us_64=low,
                   extra_interruption_delta_us=low-high)


def arrivals(cell, manifest):
    run = RUNS/cell["run_id"]/"engine"
    routes, outputs, client = (index(load(run/f"{name}.jsonl"))
                               for name in ("routes", "tokens", "per-request"))
    for m in manifest[400:]:
        rid = m["request_id"]
        r, o, c = routes[rid], outputs[rid], client[rid]
        if r["input_tokens"] != m["input_tokens"] or len(o["token_times_us"]) != m["max_tokens"]:
            raise ValueError("inconsistent counts")
        engine_delay = o["token_times_us"][0] - r["server_us"]
        if engine_delay < 0 or c["ttft_us"] is None:
            raise ValueError("invalid timestamps")
        yield dict(run_id=cell["run_id"], request_id=rid, replica=r["replica"],
                   input_tokens=m["input_tokens"], since_first_route_us=r["server_us"]-cell["first_route_us"],
                   route_to_first_token_us=engine_delay, wsl_ttft_us=c["ttft_us"])


def save_csv(path, data):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def main():
    out = ROOT/"report"
    manifests = read_inputs()
    rows, summary, tail = [], [], []
    for cap, kind in CELLS:
        label = f"S2-main{cap}"
        cell = evaluate(label, kind, manifests[kind], 1)
        saved = json.loads((RUNS/f"{label}-injection-audit-01"/"comparison.json").read_bytes())[kind]
        if any(cell[k] != saved[k] for k in ("streams", "manifest_sha256", "first_route_us", "injected_groups")):
            raise ValueError("disagrees with archived intervention")
        if (not all(cell[k] for k in ("matched", "send_valid", "drained")) or
                cell["success"] != 408 or cell["injected_success"] != 8):
            raise ValueError("incomplete or invalid intervention")
        rows.append(cell["streams"])
        new = list(arrivals(cell, manifests[kind]))
        tail.extend(new)
        main_tokens = sum(x["input_tokens"] for x in new if x["replica"] == "main")
        total_tokens = sum(x["input_tokens"] for x in new)
        engine = max(x["route_to_first_token_us"] for x in new)
        wsl = max(x["wsl_ttft_us"] for x in new)
        if wsl != cell["injected_ttft_p95_us"]:
            raise ValueError("inconsistent TTFT")
        title = "短" if kind == "short" else "长"
        summary.append(f"| [{cap} {title}](../runs/{cell['run_id']}/engine/score.json) | "
                       f"{len(cell['streams'])} | {cell['injection_span_us']/1000:.2f} | "
                       f"{cell['injected_groups']['main']}/8 | {main_tokens}/{total_tokens} | "
                       f"{engine/1e6:.3f} | {wsl/1e6:.3f} |")
    common = list(matched(rows))
    by_group = []
    for code, title in (("all", "全部"), ("main", "四次均在主组"), ("aux", "四次均在辅助组"), ("changed", "选组有变化")):
        entries = [r for r in common if code == "all" or r["group"] == code]
        if not entries:
            continue
        stats = []
        for name in NAMES:
            gaps = [r[f"max_gap_us_{name}"] for r in entries]
            stats.append(f"{percentile(gaps)/1e3:.2f}（{sum(x > 100000 for x in gaps)}）")
        delta = [r["extra_interruption_delta_us"] for r in entries]
        by_group.append(f"| {title} | {len(entries)} | " + " | ".join(stats)
                        + f" | {median(delta)/1e3:+.2f} | {sum(x < 0 for x in delta)}/{len(entries)} |")
    if not common:
        raise ValueError("no background IDs have four measurements")
    save_csv(out/"budget-injection-background.csv", common)
    save_csv(out/"budget-injection-arrivals.csv", tail)
    lines = [
        "# 主组预填预算对已有回答和新文档的影响", "",
        "六卡 EP 主组分别使用 1024 和 64 的每步 token 预算。双卡 PP 辅助组和网关规则保持相同。每档先短后长各回放一次。"
        "WSL 每秒发 10 条，前 400 条一致，每条输出 256 个 token。第 40 秒起追加相同 8 份材料的短版或长版，各输出 64 个 token。"
        "四轮均收全 408 条，发送、引擎匹配与排空检查均通过。", "",
        "## 已在出字的请求", "",
        "以第一条追加请求在网关选组时为零点。保留当时未结束、此前 100 毫秒内已提交过非首 token、随后还有可测间隔的请求，按编号取四轮交集。"
        "每条取与随后两秒相交的最长真实 token 间隔，包含跨边界的完整间隔。表内为这些最长间隔的 P95，单位毫秒，括号里是最长间隔超过 100 毫秒的流数。"
        "一次停顿不等于请求内 P95 超标。", "",
        "| 共同请求 | 条数 | 1024 短 | 1024 长 | 64 短 | 64 长 | 额外停顿变化中位数 ms | 额外停顿减轻 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|", *by_group, "",
        "逐条用长版减短版，再用预算 64 下的差减去预算 1024 下的差。负值表示这条已有请求在长文档到达时多出来的停顿变小了。"
        "每轮的后台请求共享调度步，不能把它们看作独立重复。", "",
        "## 后来的八份材料", "",
        "| 回放 | 原活跃流数 | 八次选组跨度 ms | 主组条数 | 主组输入 token / 总输入 | 选组至引擎首 token 最大值 s | WSL 最慢首字 s |",
        "|---|---:|---:|---:|---:|---:|---:|", *summary, "",
        "每批 8 条，最近秩 P95 即最大值。选组至引擎首 token 用服务器时钟，WSL 首字从实际发送算到首个非空内容，两个最大值可能来自不同请求。"
        "主组接到的输入总量、实际到达跨度、背景活跃数和选组均有变化。即使限制为四次选组相同的已有请求，也不能把全部差异归给预算。"
        "这些短窗只用于分析老请求停顿和新请求等待的取舍。", "",
        "[已有流逐条明细](budget-injection-background.csv) · [追加请求逐条明细](budget-injection-arrivals.csv) · "
        "[1024 原始对照](../runs/S2-main1024-injection-audit-01/evidence.md) · [64 原始对照](../runs/S2-main64-injection-audit-01/evidence.md) · "
        "[调度器分步记录](../runs/S2-ep6-compare-01/main-budget-steps.csv)", "",
        "在项目根目录运行 `python analysis/budget_injection.py` 可从开发回放复算。"
    ]
    (out/"主组切块.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    print("\n".join(by_group + summary))


if __name__ == "__main__":
    main()
