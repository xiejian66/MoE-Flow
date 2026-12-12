"""Measure selected development rates, preserving each WSL replay and its recovered server window."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import re
import subprocess
import sys


def run_rates(prefix, rates, gateway, services):
    if not re.fullmatch(r"[A-Za-z0-9-]+", prefix):
        raise ValueError("expected a distinct layout and deployment prefix")
    py = sys.executable
    for rate in rates:
        if not rate.is_finite() or rate <= 0:
            raise ValueError("expected a positive absolute rate")
        label = format(rate.normalize(), "f").replace(".", "p")
        schedule = Path("runs/dev-capacity-v1") / ("r" + label)
        if not (schedule / "schedule.json").exists():
            subprocess.run([py, "client/steady.py", "--split", "development", "--rate", str(rate),
                            "--target-k", str(max(8, int(rate * 256 / 10))), "--warmup-s", "40",
                            "--duration-s", "200", "--out", schedule], check=True)
        directory = Path("runs") / f"{prefix}-clean-capacity-r{label}-01"
        if not (directory / "replay/score.json").exists():
            subprocess.run([py, "client/window_round.py", schedule, directory, "--workload", "development"], check=True)
        score_path = directory / "engine/score.json"
        if not score_path.exists():
            subprocess.run([py, "eval/recover_window.py", directory, "--gateway", gateway, "--services",
                            *services, "--wait-s", "180", "--sync-after-s", "80"], check=True, stdout=subprocess.DEVNULL)
        score = json.loads(score_path.read_text())
        print(json.dumps({"run_id": directory.name, "rate": str(rate), "passes": score["passes"],
                          "planned": score["planned"], "send_valid": score["send_valid"],
                          "matched_engine": score["matched_engine"], "drained": score["drain_confirmed"],
                          "server_duration_s": score["server_window_duration_bounds_s"],
                          "queue": score["queue_edge_bounds"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", help="use a distinct prefix when the service, policy or deployment changes")
    parser.add_argument("rates", nargs="+", type=Decimal)
    parser.add_argument("--gateway", required=True, type=Path)
    parser.add_argument("--services", nargs="+", required=True, type=Path)
    args = parser.parse_args()
    run_rates(args.prefix, args.rates, args.gateway, args.services)
