"""Show loaded-link state by physical UUID and the largest sampled device allocations."""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hardware", type=Path)
    args = p.parse_args()
    devices = defaultdict(list)
    for line in args.hardware.read_text().splitlines():
        sample = json.loads(line)
        for gpu in sample.get("gpus", []):
            devices[(gpu["index"], gpu["uuid"])].append(gpu)
    writer = csv.writer(sys.stdout)
    writer.writerow(["physical_index", "uuid", "samples", "maximum_observed_gen",
                     "width_at_maximum_gen", "sampled_peak_MiB"])
    for (index, uid), rows in sorted(devices.items()):
        gen = max(int(row["pcie.link.gen.current"]) for row in rows)
        widths = Counter(row["pcie.link.width.current"] for row in rows if int(row["pcie.link.gen.current"]) == gen)
        writer.writerow([index, uid, len(rows), gen, widths.most_common(1)[0][0],
                         max(int(row["memory.used"]) for row in rows)])
