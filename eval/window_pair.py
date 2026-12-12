"""Compare two scored pressure windows under identical arrivals and fixed routing."""
import argparse
import json
from pathlib import Path

from wire_pair import assignments, compare_latency, replica_metrics


def compare(manifest, parent, candidate, output):
    routes = assignments(manifest, parent/"routes.jsonl", candidate/"routes.jsonl")
    output.mkdir(parents=True, exist_ok=True)
    (output/"routing.json").write_text(json.dumps(routes, indent=2)+"\n")
    groups = [None] + (list(routes["base_counts"]) if routes["identical"] else [])
    for group in groups:
        compare_latency(parent, candidate, group, output/(group or "whole"))

    summary = {"routing_identical": routes["identical"], "all_scheduled": routes["planned"]}
    keys = ("client_run_id", "manifest_sha256", "window_start_s", "window_duration_s",
            "planned", "success", "passes", "send_valid", "pass_ratio", "drain_confirmed",
            "tokens_matched", "engine_window_s", "output_tokens_s", "queue_edge_bounds",
            "guaranteed_coverage_lower_bound", "failure_reasons")
    for name, directory in [("parent", parent), ("candidate", candidate)]:
        score = json.loads((directory/"score.json").read_text())
        summary[name] = {k:score[k] for k in keys}
        summary[name]["by_replica"] = replica_metrics(directory)
    (output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("manifest", "parent", "candidate", "out"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    result = compare(args.manifest, args.parent, args.candidate, args.out)
    for side in ("parent", "candidate"):
        print(side, result[side]["client_run_id"], result[side]["passes"], "/", result[side]["planned"])
