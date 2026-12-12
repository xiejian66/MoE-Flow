"""Choose one development PP2 layer split from paired device forward and sampler times."""
import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"cuda"))
from fit_stages import match


def estimate(pairs, first_layers):
    # Approximate forward time by layer count at fixed batch. Keep the
    # measured terminal sampler on the second stage under every candidate.
    return sum(max(a["forward_ms"] * first_layers / 24,
                   b["forward_ms"] * (48 - first_layers) / 24 + b["sample_ms"])
               for a, b in pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("--request-contains", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pairs, omitted = match(args.events.glob("*.jsonl"))
    pairs = [(a, b) for a, b in pairs if all(args.request_contains in row[0] for row in a["schedule"])]
    if omitted or not pairs or any(b["sample_ms"] is None for _, b in pairs):
        raise ValueError("need complete paired observations including the terminal sampler")
    groups = {"all": pairs, "multiple_requests": [(a,b) for a,b in pairs if a["requests"] >= 2],
              "decode_7_or_9": [(a,b) for a,b in pairs if a["requests"] in (7,9) and a["prefill_rows"] == 0]}
    with args.out.open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(["observed_batches","n","first_layers","last_layers","sum_estimated_bottleneck_ms","ratio_to_24_24"])
        for name, group in groups.items():
            if group:
                base = estimate(group, 24)
                for n in range(1,48):
                    cost = estimate(group, n)
                    out.writerow([name, len(group), n, 48-n, cost, cost/base])
