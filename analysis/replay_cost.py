"""Compute replay card-minutes from same-host probes and deployed physical GPU assignments."""
import argparse
import csv
import json
from pathlib import Path, PurePosixPath

from gpu_budget import assigned


def recovered(archive, name):
    parts = PurePosixPath(name.replace("\\", "/")).parts
    if "runs" not in parts:
        raise ValueError(f"path outside run archive: {name}")
    return archive.joinpath(*parts[parts.index("runs")+1:])


def summarize(archive, cmdfile):
    args = json.loads(cmdfile.read_bytes())
    score = json.loads((cmdfile.parent/"score.json").read_bytes())
    clocks = [recovered(archive, args[args.index(flag)+1]) for flag in ("--clock","--clock-after")]
    start = json.loads(clocks[0].read_bytes())["probes"][0]["server_us"]
    stop = json.loads(clocks[1].read_bytes())["probes"][-1]["server_us"]
    services = sorted({recovered(archive, arg).parent for arg in args
                       if PurePosixPath(arg.replace("\\", "/")).name.startswith("tokens-")})
    if not services or stop <= start:
        raise ValueError("missing deployed service or server wall interval")
    cards = {uuid for service in services for uuid in assigned(service)}
    elapsed = (stop-start) / 1e6
    return dict(run=score["client_run_id"], engines=" ".join(s.name for s in services),
                start_server_us=start, stop_server_us=stop, elapsed_s=elapsed,
                physical_cards=len(cards), assigned_card_minutes=elapsed*len(cards)/60,
                whole_machine_card_minutes=elapsed*8/60, send_valid=score["send_valid"],
                score=(cmdfile.parent.relative_to(archive)/"score.json").as_posix())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    costs, missing = {}, []
    for directory in sorted(args.archive.iterdir()):
        for command in [directory/p/"assemble-command.json" for p in ("engine","assembled","")]:
            if not command.is_file():
                continue
            try:
                row = summarize(args.archive, command)
            except (ValueError, OSError, KeyError, IndexError) as exc:
                missing.append([str(command.relative_to(args.archive)), str(exc)])
                continue
            key = (row["run"], row["start_server_us"], row["stop_server_us"])
            costs.setdefault(key, row)
    if not costs:
        raise ValueError("no runs with both time probes and physical GPU assignments")
    with args.out.open("w", newline="", encoding="utf8") as f:
        out = csv.DictWriter(f, fieldnames=list(next(iter(costs.values()))))
        out.writeheader()
        out.writerows(sorted(costs.values(), key=lambda r:r["start_server_us"]))
    with args.out.with_suffix(".unresolved.csv").open("w", newline="", encoding="utf8") as f:
        out = csv.writer(f)
        out.writerow(["source","reason"])
        out.writerows(missing)
