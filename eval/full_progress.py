"""Count observed progressing streams across a complete service replay, including warmup and drain."""
import argparse
import json
from pathlib import Path
from score import coverage, load


def full_progress(engine):
    rows = load(engine / "tokens.jsonl")
    nonempty = [r for r in rows if r["token_times_us"]]
    score = json.loads((engine / "score.json").read_text())
    result = dict(scope="First to last observed commit, including warmup and drain",
                  client_run_id=score["client_run_id"], admissions=score["route_count"], token_records=len(rows),
                  admitted_without_token_record=score.get("routed_without_token_record", []))
    if nonempty:
        first = min(r["token_times_us"][0] for r in nonempty)
        last = max(r["token_times_us"][-1] for r in nonempty)
        result.update(first_commit_us=first, last_commit_us=last,
                      **coverage(nonempty, first, last+1, 100_000, [8,16,32,64,128,256]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    args = parser.parse_args()
    print(json.dumps(full_progress(args.engine), indent=2))
