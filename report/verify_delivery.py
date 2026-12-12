"""Read-only cross-check of the frozen contract, tables and local evidence links.

Run from either Windows or WSL with a standard-library Python. This checks the
stored verification results. Repeating the original scoring is documented in
reproduce.md. No network connection or model is used here.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = ROOT / "runs"
FROZEN = RUNS / "frozen-01"


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def table(name):
    with (HERE / (name+".csv")).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def unique(rows, key):
    by_id = {r[key]: r for r in rows}
    require(len(by_id)==len(rows) and "" not in by_id, "missing or repeated "+key)
    return by_id


def paired_counts(measurements, verification, planned, checked, key):
    data = unique(measurements, "run_id")
    prior = unique(verification, "run_id")
    require(data and data.keys()==prior.keys(), "table and verification cover different runs")
    for name, r in data.items():
        q = prior[name]
        digest = r[key]
        if not digest and key=="manifest_sha256" and not r["phase"]:
            # Five early development summaries predate the digest column. Use
            # the client's own manifest fingerprint, as verify_archive does.
            folder=RUNS/name
            path=next(p/"client-meta.json" for p in (folder/"measure/replay",folder/"replay",folder)
                      if (p/"client-meta.json").is_file())
            digest=json.loads(path.read_bytes())["manifest_sha256"]
        require(digest and q["matched"]=="True" and digest==q["manifest_sha256"]
                and int(r[planned])==int(q[checked]), "inconsistent verification for "+name)
    return len(data), sum(int(r[planned]) for r in measurements)


def links():
    files = [*HERE.rglob("*.md"), RUNS/"执行记录.md", ROOT/"先看结果.md"]
    n = 0
    for p in files:
        fenced = False
        for t in p.read_text(encoding="utf-8-sig").splitlines():
            if t.lstrip().startswith("```"):
                fenced = not fenced
            if fenced:
                continue
            for ref in re.findall(r"\]\(([^)]+)\)", t):
                if ref.startswith(("https:", "http:", "mailto:", "#")):
                    continue
                target = p.parent / unquote(ref.split("#")[0])
                require(target.exists(), f"missing link in {p.name}: {ref}")
                n += 1
    return n


def release_status():
    path=RUNS/"server-budget-1212/session-closed.json"
    status=json.loads(path.read_bytes())
    deadline=json.loads((RUNS/"server-budget-1212/registration.json").read_bytes())["server_until"]
    require(status["server_until"]==deadline and
            datetime.fromisoformat(status["closed_at"])<datetime.fromisoformat(deadline),
            "check actual transport stop time")
    require(not status["project_units_active"] and not status["wsl_18000_listening"] and
            not status["timing_active"] and (RUNS/".collection-complete").exists() and
            not (RUNS/".timing-active").exists(), "check local project session state")
    saved=unique(status["verified_releases"],"run")
    deployments={p.parent.name for prefix in ("formal","heldout","challenge")
                 for p in RUNS.glob(f"{prefix}-8f42bf7a-*/layout.json")}
    require(deployments and saved.keys()==deployments, "incomplete release list")
    for name in deployments:
        receipt=json.loads((RUNS/name/"shutdown.json").read_bytes())
        mem=receipt["memory_used_mib"]
        require(receipt["run_id"]==name and (RUNS/name/"stopped").is_file() and
                set(mem)==set(map(str,range(8))) and min(mem.values())>=0 and
                max(mem.values())==saved[name]["max_mib"]<=30, "missing release proof for "+name)
    return dict(verified_deployments=len(deployments), project_session_closed=status["closed_at"],
                final_collection=status["final_collection"])


def archive():
    manifest=RUNS/"archive.sha256"
    recorded=set()
    for line in manifest.read_text(encoding="utf8").splitlines():
        expected, name = line.split("  ", 1)
        p=(RUNS/name).resolve(strict=True)
        require(name not in recorded and p.is_relative_to(RUNS) and sha(p)==expected, "archive mismatch: "+name)
        recorded.add(name)
    actual={p.relative_to(RUNS).as_posix() for p in RUNS.rglob("*") if p.is_file() and p!=manifest}
    require(recorded==actual, "archive membership changed: "+str(sorted(actual^recorded)[:4]))
    return dict(archive_files=len(actual), manifest_sha256=sha(manifest))


def audit(include_archive=False):
    for stem in ("choice","selection","contract"):
        want=(FROZEN/(stem+".sha256")).read_text(encoding="utf8").split()[0]
        require(sha(FROZEN/(stem+".json"))==want, "changed "+stem)
    contract=json.loads((FROZEN/"contract.json").read_bytes())
    for name, expected in contract["local_sources_sha256"].items():
        require(sha(ROOT/name)==expected, "frozen code changed: "+name)
    scores, arrivals=paired_counts(table("overall"),table("score-verification"),
                                   "planned","planned_checked","manifest_sha256")
    splits, questions=paired_counts(table("quality"),table("quality-verification"),
                                    "questions","questions_checked","sha256")
    indices=table("evidence-index")
    for row in indices:
        require(row["local_path"] and (ROOT/row["local_path"]).exists(), "missing evidence: "+row["local_path"])
    schedule=table("frozen-schedule")
    attempts=unique(table("frozen-attempts"),"run_id")
    chosen={r["selected_run_id"] for r in schedule if r["status"]=="selected"}
    require(all(r["contract_sha256"]==want for r in schedule)
            and len(chosen)==sum(r["status"]=="selected" for r in schedule)
            and chosen=={k for k,r in attempts.items() if r["selected"]=="True"},
            "schedule and attempts disagree")
    long_windows=[s for s in schedule if s["phase"] in {"primary","challenge"}]
    accepted=unique(table("acceptance"),"run_id")
    require(len(long_windows)==38 and set(accepted)=={s["selected_run_id"] for s in long_windows
                                                    if s["status"]=="selected"}, "missing long-window evidence")
    for rid,r in accepted.items():
        require(attempts[rid]["matched_engine"]=="True" and attempts[rid]["send_valid"]=="True"
                and (ROOT/r["source"]).is_file(), "invalid long-window record "+rid)
    result=dict(contract_sha256=want, local_sources=len(contract["local_sources_sha256"]),
                verified_score_rows=scores, planned_arrivals=arrivals, verified_qa_splits=splits,
                repeated_question_records=questions, evidence_index_rows=len(indices),
                local_markdown_links=links(), scheduled_long_windows=len(long_windows),
                comparable_long_windows=len(accepted), passed_k64=sum("64" in r["accepted"] for r in accepted.values()))
    result.update(release_status())
    if include_archive:
        result.update(archive())
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive",action="store_true",help="re-read and hash every recovered evidence file")
    args=cli.parse_args()
    print(json.dumps(audit(args.archive),ensure_ascii=False,indent=2))
