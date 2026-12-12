"""Recompute indexed WSL measurements using isolated per-run events, without sending requests."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

from score import index, rows_from, score


ROOT = Path(__file__).resolve().parents[1]


def package_path(value):
    path = Path(value)
    if "runs" in path.parts:
        path = Path(*path.parts[path.parts.index("runs"):])
    result = (ROOT/path).resolve()
    if not result.is_relative_to(ROOT/"runs"):
        raise ValueError(f"unexpected data path {value}")
    return result


def verify(row, temp):
    source = package_path(row["source"])
    old = json.loads(source.read_text(encoding="utf8"))
    run = package_path(Path("runs")/row["run_id"])
    run = next(folder for folder in (run/"measure/replay",run/"replay",run)
               if (folder/"client-meta.json").is_file())
    meta = json.loads((run/"client-meta.json").read_text(encoding="utf8"))
    engine = source.parent
    token, queue = engine/"tokens.jsonl", engine/"queue.jsonl"
    detail = temp/"requests.jsonl"
    current = score(SimpleNamespace(
        manifest=package_path(meta["command"][1]), run=run, start_s=old.get("window_start_s",0),
        duration_s=old["window_duration_s"], lag_limit_ms=old["lag_limit_ms"],
        tokens=token if token.exists() else None, queue=queue if queue.exists() else None,
        server_start_us=old.get("server_start_us"), server_stop_us=old.get("server_stop_us"),
        details=detail))
    # Engine assembly also checks routed IDs. The frozen acceptance and clock
    # bounds are checked from pre/post probes by the original assembly command.
    if token.exists() and (engine/"routes.jsonl").exists():
        tokens = index(list(rows_from(token)))
        routes = index(list(rows_from(engine/"routes.jsonl")))
        if "matched_engine" in current:
            current["matched_engine"] &= routes.keys() == tokens.keys()
        current["tokens_matched"] = len(tokens)
        current["route_count"] = len(routes)
    # Histogram keys are integers in memory and strings in the JSON archive.
    current=json.loads(json.dumps(current))
    common = sorted((current.keys() & old.keys()) - {"accepted_levels"})
    different = [k for k in common if old[k] != current[k]]
    original = next((engine/name for name in ("per-request.jsonl", "request-scores.jsonl")
                     if (engine/name).exists()), None)
    if original is not None:
        prior = index(list(rows_from(original)))
        refreshed = index(list(rows_from(detail)))
        if prior.keys() != refreshed.keys():
            different.append("request_ids")
        elif any(prior[rid][k] != after[k] for rid, after in refreshed.items()
                 for k in prior[rid].keys() & after.keys()):
            different.append("per_request_values")
    expected={k:old[k] for k in common if not isinstance(old[k], (dict,list))}
    if "progress" in current:
        progress=current["progress"]
        expected.update({k:progress[k] for k in ("peak_progressing","mean_progressing")})
        expected.update({"coverage_k"+k:v for k,v in progress["fraction_at_or_above"].items()})
        # Count the lowest stream levels until their total exceeds the allowed 10% shortfall.
        low=0
        for k,elapsed in sorted(progress["duration_us_by_progressing_count"].items(),key=lambda p:int(p[0])):
            low+=elapsed
            if low*10>progress["window_us"]:
                expected["progressing_k90_estimate"]=int(k)
                break
    csv_diff = [k for k,v in expected.items() if k in row and row[k] != ("" if v is None else str(v))]
    different.extend("csv."+k for k in csv_diff)
    return dict(source=row["source"], run_id=row["run_id"], manifest_sha256=meta["manifest_sha256"],
                planned_checked=current["planned"], passes_checked=current["passes"],
                per_request_checked=original is not None, engine_events_checked=token.exists(),
                fields_checked=len(common), csv_fields_checked=sum(k in row for k in expected),
                matched=not different, discrepancies=" ".join(different))


def main(args):
    with args.table.open(encoding="utf-8-sig",newline="") as f:
        source = [r for r in csv.DictReader(f) if args.run is None or r["run_id"]==args.run]
    if not source or len({r["run_id"] for r in source})!=len(source):
        raise ValueError("missing or duplicate run IDs")
    with tempfile.TemporaryDirectory() as folder:
        rows = [verify(r,Path(folder)) for r in source]
    if args.out:
        with args.out.open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    failures = [r for r in rows if not r["matched"]]
    print(json.dumps(dict(runs=len(rows),arrivals=sum(r["planned_checked"] for r in rows),
        matched=len(rows)-len(failures),differences={r["run_id"]:r["discrepancies"] for r in failures}),
        ensure_ascii=False))
    return int(bool(failures))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table",type=Path,default=ROOT/"report/overall.csv")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--run")
    raise SystemExit(main(parser.parse_args()))
