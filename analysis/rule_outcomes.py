"""Judge the preregistered communication votes against fixed-route WSL replays."""
import argparse
import csv
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evidence(mixed, quality):
    score = load(mixed/"score.json")
    quality_score = load(quality/"quality.json")
    qa = {r["request_id"]: (r["doc_id"], r["prefix_sha256"], tuple(r["answer_ids"]))
          for r in rows(quality/"quality-rows.jsonl")}
    if not load(quality/"aux-routes.json")["matched"]:
        raise ValueError(f"unconfirmed auxiliary quality path at {quality}")
    route = {r["request_id"]: r["replica"] for r in rows(mixed/"routes.jsonl")}
    return score, route, quality_score, qa


def classify(vote, winner):
    if vote == "unresolved":
        return "abstained"
    if winner in ("invalid", "tie"):
        return winner
    return "correct" if vote == winner else ("false_promotion" if vote == "child" else "missed_child")


def main(args):
    paths = {mode: (mixed, qa) for mode, mixed, qa in args.entry}
    evidence_by_mode = {mode: evidence(Path(mixed), Path(qa)) for mode, (mixed, qa) in paths.items()}
    native, route, nq, native_qa = evidence_by_mode["native"]
    if set(evidence_by_mode) != {"native","C0","C1","C2","C3"}:
        raise ValueError("provide native and C0 through C3")
    stats = {}
    for mode, (score, routes, q, qa) in evidence_by_mode.items():
        expected_workload = "development"
        if mode in args.reconnect_original:
            first = load(args.reconnect_original[mode]/"score.json")
            if (first["workload"] != "development" or first["manifest_sha256"] != score["manifest_sha256"]
                    or first["failure_reasons"]["transport_or_incomplete"] == 0):
                raise ValueError(f"missing original transport-failed development run at {mode}")
            expected_workload = "diagnostic"
        if (score["manifest_sha256"] != native["manifest_sha256"] or qa != native_qa
                or score["workload"] != expected_workload):
            raise ValueError(f"unmatched comparison at {mode}")
        complete_qa = (q["questions_with_generation_and_nll"] == nq["questions_with_generation_and_nll"]
                       == len(native_qa) and q["reference_tokens"] == nq["reference_tokens"])
        stats[mode] = dict(valid=score["send_valid"] and score["matched_engine"] and routes == route,
                           passes=score["passes"], tail=score["p95_of_request_chunk_p95_us"],
                           quality_gate=(q["f1"] >= nq["f1"] - 1 and
                                         q["nll_nats_per_token"] <= nq["nll_nats_per_token"] + .01)
                           if complete_qa else None)
    with args.predictions.open(newline="") as src, args.out.open("x", newline="") as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=[*reader.fieldnames, "parent_passes", "child_passes",
             "child_minus_parent_visible_tail_us", "winner", "baseline_result", "revised_result",
             "parent_within_native_quality_gate", "child_within_native_quality_gate",
             "parent_mixed", "child_mixed", "parent_original_mixed", "child_original_mixed"])
        writer.writeheader()
        for row in reader:
            p, c = (stats[row[k]] for k in ("parent","child"))
            diff = c["tail"] - p["tail"] if c["tail"] is not None and p["tail"] is not None else None
            if not (c["valid"] and p["valid"]):
                winner = "invalid"
            elif c["passes"] != p["passes"]:
                winner = "child" if c["passes"] > p["passes"] else "parent"
            elif diff is None or diff == 0:
                winner = "tie"
            else:
                winner = "child" if diff < 0 else "parent"
            writer.writerow(dict(**row, parent_passes=p["passes"], child_passes=c["passes"],
                                 child_minus_parent_visible_tail_us=diff, winner=winner,
                                 baseline_result=classify(row["baseline_vote"], winner),
                                 revised_result=classify(row["revised_vote"], winner),
                                 parent_within_native_quality_gate=p["quality_gate"],
                                 child_within_native_quality_gate=c["quality_gate"],
                                 parent_mixed=paths[row["parent"]][0], child_mixed=paths[row["child"]][0],
                                 parent_original_mixed=args.reconnect_original.get(row["parent"]),
                                 child_original_mixed=args.reconnect_original.get(row["child"])))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("predictions", type=Path)
    cli.add_argument("--entry", nargs=3, action="append", required=True, metavar=("MODE","ASSEMBLED","QUALITY"))
    cli.add_argument("--reconnect-original", nargs=2, action="append", default=[], metavar=("MODE","ASSEMBLED"),
                     help="For separately reported sensitivity only: identify the original scheduled failure.")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.reconnect_original = {mode: Path(assembled) for mode, assembled in args.reconnect_original}
    main(args)
