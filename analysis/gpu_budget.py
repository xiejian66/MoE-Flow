"""Recover allocated card-minutes from native service-lifetime GPU samples."""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path


def assigned(directory):
    config = directory / "launch.env"
    if config.exists():
        for line in config.read_text().splitlines():
            if line.startswith("CUDA_VISIBLE_DEVICES="):
                return line.partition("=")[2].split(",")
    # The original A0 launcher printed the ordered UUID list near startup.
    with (directory / "serve.log").open(encoding="utf8", errors="replace") as log:
        for _, line in zip(range(20), log):
            if line.startswith("GPU-"):
                return line.strip().split(",")
    raise ValueError(f"missing GPU assignment for {directory}")


def reservation(directory):
    devices = set(assigned(directory))
    first, last = {}, {}
    max_gap = 0.0
    with (directory / "gpus.csv").open() as f:
        for row in csv.reader(f, skipinitialspace=True):
            if len(row) != 6 or row[2] not in devices:
                continue
            card = row[2]
            stamp = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f")
            first.setdefault(card, stamp)
            if card in last:
                gap = (stamp - last[card]).total_seconds()
                if gap < 0:
                    raise ValueError(f"nonmonotonic GPU log in {directory}")
                max_gap = max(max_gap, gap)
            last[card] = stamp
    if set(first) != devices:
        raise ValueError(f"incomplete assigned GPU records in {directory}")
    minutes = sum((last[g] - first[g]).total_seconds() for g in devices) / 60
    # The observer was attached several minutes into the first BF16 run.
    # Include its clocked service startup in the reservation budget separately.
    with (directory / "serve.log").open(encoding="utf8") as log:
        started = datetime.fromisoformat(log.readline().strip()).astimezone(timezone.utc).replace(tzinfo=None)
    wall_minutes = sum((last[g] - started).total_seconds() for g in devices) / 60
    return dict(engine_run=directory.name, assigned_cards=len(devices),
                service_launch_utc=started.isoformat(), launch_to_last_sample_card_minutes=round(wall_minutes, 4),
                observed_start_utc=min(first.values()).isoformat(),
                observed_end_utc=max(last.values()).isoformat(),
                observed_allocated_card_minutes=round(minutes, 4),
                longest_sampling_gap_s=round(max_gap, 3))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine_runs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = [reservation(d) for d in a.engine_runs]
    with a.out.open("w", newline="", encoding="utf8") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
