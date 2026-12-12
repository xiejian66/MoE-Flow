"""Find a measured development capacity bracket from fixed short screens and longer matched-rate windows."""
import argparse
from decimal import Decimal, ROUND_FLOOR
import json
from pathlib import Path
from capacity_round import run_rates

GRID = tuple(map(Decimal, ["0.05", "0.1", "0.5", "1", "2", "2.5", "5", "10"]))


def bracket_summary(observed):
    passed = [r for r, value in observed.items() if value == 'passed']
    high = max(passed, default=None)
    low_failure = min((r for r, value in observed.items()
                       if value == 'failed' and high is not None and r > high), default=None)
    midpoint = None
    if low_failure is not None and low_failure - high >= 1:
        midpoint = ((low_failure + high) * 2).to_integral_value(rounding=ROUND_FLOOR) / 4
    return dict(extended={str(r): v for r, v in sorted(observed.items())},
                highest_observed_pass=str(high) if high is not None else None,
                next_observed_failure=str(low_failure) if low_failure is not None else None,
                common_midpoint_to_compare=str(midpoint) if midpoint is not None else None)


def result(rate, prefix, gateway, services):
    run_rates(prefix, [rate], gateway, services)
    label = format(rate, "f").replace(".", "p")
    path = Path("runs") / f"{prefix}-clean-capacity-r{label}-01" / "engine/score.json"
    row = json.loads(path.read_text())
    if not (row["send_valid"] and row["matched_engine"] and row["drain_confirmed"] and
            row["planned"] >= 24 and row["server_window_duration_bounds_s"][0] >= 180):
        return "unresolved"
    if row["pass_ratio"] < .95 or row["queue_edge_bounds"].get("certified_unstable"):
        return "failed"
    if row["queue_edge_bounds"].get("certified_stable") is True:
        return "passed"
    return "unresolved"


def brackets(a):
    rates = [r for r in GRID if a.min_rate <= r <= a.max_rate]
    screens = {}
    for p in Path("runs").glob(a.screen_prefix + "-decode-r*/score.json"):
        rate = Decimal(p.parent.name.rsplit("-r", 1)[1].replace("p", "."))
        s = json.loads(p.read_text())
        if rate in rates and s["send_valid"]:
            screens[rate] = s["pass_ratio"]
    if not screens:
        raise ValueError("no valid screens for this deployment")
    first = max((r for r, fraction in screens.items() if fraction >= .95), default=min(screens))
    observed = {}
    def measure(rate):
        observed[rate] = result(rate, a.prefix, a.gateway, a.services)
    for p in Path("runs").glob(a.prefix+"-clean-capacity-r*-01/engine/score.json"):
        rate = Decimal(p.parents[1].name.rsplit("-r", 1)[1].removesuffix("-01").replace("p", "."))
        if rate in rates:
            measure(rate)
    if first not in observed:
        measure(first)
    for lower in reversed([r for r in rates if r < first]):
        if "passed" in observed.values():
            break
        if lower not in observed:
            measure(lower)
    passed = [r for r,v in observed.items() if v == "passed"]
    if passed:
        for higher in [r for r in rates if r > max(passed)]:
            if observed.get(higher) is None:
                measure(higher)
            if observed[higher] == "failed":
                break
    output = dict(screens={str(r):v for r,v in sorted(screens.items())}, **bracket_summary(observed))
    destination = Path("runs") / (a.prefix+"-capacity-bracket.json")
    destination.write_text(json.dumps(output, indent=2)+"\n")
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix")
    parser.add_argument("screen_prefix")
    parser.add_argument("--gateway", required=True, type=Path)
    parser.add_argument("--services", nargs="+", required=True, type=Path)
    parser.add_argument("--min-rate", type=Decimal, default=Decimal("0.1"))
    parser.add_argument("--max-rate", type=Decimal, default=Decimal("10"))
    brackets(parser.parse_args())
