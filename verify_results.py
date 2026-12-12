"""Validate the shipped paired sample without a model, server, or third-party packages."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import math

REPORT = Path(__file__).resolve().parent / "report"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(name):
    with (REPORT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    path = REPORT / "round2-requests.csv"
    summary = json.loads((REPORT / "round2-summary.json").read_bytes())
    check(hashlib.sha256(path.read_bytes()).hexdigest() == summary["requests_sha256"], "changed CSV")
    rows = read(path.name)
    n = len(rows)
    check(n == summary["all"]["count"] == 1550, "incomplete comparison")
    check(len({r["request_id"] for r in rows}) == n, "repeated request ID")
    check(Counter(int(r["prompt"]) for r in rows) == {127: 169, 128: 1381}, "input lengths")
    check(all(math.isclose(float(r["offset_s"]), i / 2.5)
              for i, r in enumerate(rows)), "unexpected workload")
    acceptance = {r["variant"]: r for r in read("acceptance.csv")
                  if r["phase"] == "primary" and r["round"] == "2"}
    for label in ("A2", "B"):
        a = acceptance[label]
        check(a["run_id"] == summary[label]["run"] and int(a["incomplete"]) == 0
              and int(a["planned"]) == n and a["manifest_sha256"] == summary["manifest_sha256"]
              and a["contract_sha256"] == summary["contract_sha256"], "run mismatch")
        count = 0
        for r in rows:
            first = int(r[label + "_first_us"])
            total = int(r[label + "_end_us"]) - int(r[label + "_send_us"])
            check(total == int(r[label + "_total_us"]) and 0 <= first <= total, "invalid timestamps")
            ok = first <= 2_000_000 and int(r[label + "_visible_gap_us"]) <= 100_000
            check(str(ok) == r[label + "_pass_slo"], "latency classification")
            count += int(ok)
        check(count == int(a["passed"]) == summary["all"][label + "_passes"], "SLO count")
        check(math.isclose(count / 620, float(a["goodput_rps"])), "goodput")
        print(f"{label}  {count}/{n} within target  {count/620:.3f} req/s")
    check(Counter(r["B_group"] for r in rows) == {"main": 852, "aux": 698}, "routing counts")
    for name in ("first", "total", "visible_gap", "engine_gap"):
        obs = {}
        for label in ("A2", "B"):
            obs[label] = [int(r[f"{label}_{name}_us"]) for r in rows]
            p95 = sorted(obs[label])[math.ceil(.95*n)-1]
            check(p95 == summary["all"][name][label]["p95"], f"{name} P95")
            print(f"{name:12}  {label} P95 {p95/1000:.3f} ms")
        faster = sum(b < a for a, b in zip(obs["A2"], obs["B"]))
        check(faster == summary["all"][name]["faster"], "paired count")
        print(f"{name:12}  B lower in {faster}/{n}")


if __name__ == "__main__":
    main()
