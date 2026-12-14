"""Recompute latency, per-request SLOs, paired effects and quality gates offline."""
import csv
import hashlib
import math
from pathlib import Path

DATA = Path(__file__).resolve().parent / "report" / "b1"
DIGESTS = {
    "long": "50e0f1c8fe2514e20470779ee8bd17de0fe58c58bb057fffea385efa9284f167",
    "quality": "58246594ddd915b2f4699d440cef510822170ebdef94809f5703c7ac7935197f",
    "short": "ca4486c5e89d4ca4026984c8b5b3f3ca13e30e66493744477971729da1846a22",
    "windows": "d2587b8c0bd3cb4acd58650ce2bd3e6c776d97154e49dcdf14936c1541b7d124",
}
LONG = ("A5", "B1", "Final1", "Final2", "B2")
SHORT = ("F", "FM", "FMJ", "B", "M", "MJ", "MJR")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(name):
    file = DATA / (name + ".csv")
    require(hashlib.sha256(file.read_bytes()).hexdigest() == DIGESTS[name], f"{name} digest")
    with file.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def p95(values):
    return sorted(values)[math.ceil(len(values) * 95 / 100) - 1]


def column(rows, tag, metric):
    return [int(r[f"{tag}_{metric}_us"]) for r in rows]


def check_window(rows, tag, summary):
    times, first, gap, itl, decode = (
        column(rows, tag, m) for m in ("elapsed", "ttft", "gap", "itl", "decode")
    )
    group = [r[tag + "_group"] for r in rows]
    require(set(group) == {"E", "P"}, tag + " replica labels")
    require(all(0 < t < e for t, e in zip(first, times)), tag + " timing")
    require(min(gap + itl + decode) > 0, tag + " intervals")
    passed = sum(t <= 2_000_000 and g <= 100_000 for t, g in zip(first, gap))
    stats = dict(elapsed_p95_ms=p95(times) / 1000, ttft_p95_ms=p95(first) / 1000,
                 visible_gap_p95_ms=p95(gap) / 1000, itl_p95_ms=p95(itl) / 1000,
                 tpot_p95_ms=p95(decode) / 255_000, passes=passed, ep6_count=group.count("E"))
    for field, value in stats.items():
        require(math.isclose(value, float(summary[field]), rel_tol=0, abs_tol=1e-8),
                f"{tag} mismatch in {field}")
    print(f"{tag:7} P95 {p95(times)/1000:9.3f} ms   TTFT {p95(first)/1000:7.3f} ms   "
          f"gap {p95(gap)/1000:7.3f} ms   SLO {passed}/{len(rows)}")
    if tag in LONG:
        tail = sorted(range(len(rows)), key=times.__getitem__)[-233:]
        require({group[i] for i in tail} == ({"E"} if tag == "A5" else {"P"}), tag + " slowest 5%")
        require(max(first) <= 2_000_000, tag + " first content")
        require(passed < math.ceil(len(rows)*.95), tag + " expected SLO miss")
        if tag.startswith("Final"):
            print(f"        reported active-64 lower bound {float(summary['c64_lower_pct']):.3f}%, "
                  f"SLO shortfall {math.ceil(len(rows)*.95) - passed}")
    return p95(times)


def roster(rows, n):
    require(len(rows) == n, "record count")
    require(all(int(r["index"]) == i and r["input_tokens"] in {"127", "128"}
                and r["output_tokens"] == "256" for i, r in enumerate(rows)), "request shape")
    require({int(r["pattern"]) for r in rows} == set(range(1, 38)), "prompt coverage")
    return [(r["pattern"], r["input_tokens"]) for r in rows]


def quality_scores():
    scores = {}
    for r in read("quality"):
        key = r["run"], r["replica"]
        require(key not in scores and (r["documents"], r["questions"], r["reference_tokens"])
                == ("37", "55", "742"), "quality coverage")
        scores[key] = float(r["f1"]), float(r["nll_nats_per_token"])
    require(set(scores) == {(k, g) for k in LONG for g in ("ep6", "pp2")}, "quality groups")
    return scores


def main():
    long_rows, short_rows = read("long"), read("short")
    require(roster(long_rows, 4650)[:450] == roster(short_rows, 450), "screen overlap")
    summaries = {r["run"]: r for r in read("windows")}
    require(set(summaries) == set(LONG + SHORT), "window set")
    latency = {k: check_window(long_rows if k in LONG else short_rows, k, summaries[k])
               for k in LONG + SHORT}

    require(all(r["F_group"] == r["FM_group"] == r["FMJ_group"] for r in short_rows),
            "fixed-assignment mismatch")
    pp2 = [r for r in short_rows if r["F_group"] == "P"]
    faster = sum(int(r["FMJ_elapsed_us"]) < int(r["FM_elapsed_us"]) for r in pp2)
    require((faster, len(pp2)) == (197, 211), "J effect on PP2")
    print(f"\nFixed assignment, M -> M+J, faster on {faster}/{len(pp2)} PP2 requests")
    for a, b in (("F", "FM"), ("FM", "FMJ"), ("B", "M"), ("M", "MJ"), ("MJ", "MJR")):
        print(f"{a} -> {b}  P95 reduction {1-latency[b]/latency[a]:.3%}")

    scores = quality_scores()
    spread = abs(latency["B1"] - latency["B2"])
    print(f"\nB repeats differ by {spread/1000:.3f} ms")
    for a, b in (("B1", "Final1"), ("B2", "Final2"), ("A5", "Final1"), ("A5", "Final2")):
        saving = latency[a] - latency[b]
        print(f"{a} -> {b}  {saving/1000:.3f} ms  {saving/latency[a]:.4%} lower")
        if a != "A5":
            require(saving > spread, "paired effect versus baseline spread")
            x, y = (p95(column(long_rows[450:], k, "elapsed")) for k in (a, b))
            print(f"  Excluding first 450 requests, P95 reduction {1-y/x:.2%}")
        failures = []
        for g in ("ep6", "pp2"):
            f1, nll = (v-u for u, v in zip(scores[a, g], scores[b, g]))
            ok = f1 >= -1 and nll <= .010
            if not ok:
                failures.append(g)
            print(f"  {g}  F1 {f1:+.6f}  NLL {nll:+.6f}  {'PASS' if ok else 'FAIL'}")
        expected = [] if b == "Final2" else (["pp2"] if a == "B1" else ["ep6", "pp2"])
        require(failures == expected, "quality decision")
    print("\nEvidence verified. Sustained-64 acceptance FAILED. Forward quality gate FAILED.")


if __name__ == "__main__":
    main()
