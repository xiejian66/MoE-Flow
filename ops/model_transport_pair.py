"""A5/backlog development-only ABBA. The launcher already owns .client-queue.lock."""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
SCHEDULE = RUNS / "dev-pressure-v1/r7p5"
MANIFEST = SCHEDULE / "manifest.jsonl"
DIGEST = "6e23c0172ce35d6e9a4fce4d3b75af50d0362b75fad7e7200dd72b53aec378b6"
PY = [sys.executable, "-B", "-X", "utf8"]
WINDOW = ["--start-s", "30", "--duration-s", "60", "--lag-limit-ms", "20"]
FIELDS = ("success", "passes", "send_valid", "matched_engine", "drain_confirmed",
          "p95_ttft_us", "p95_of_request_chunk_p95_us", "p95_of_request_itl_p95_us")
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
from client.clock_probe import probe
from client.drain import observe
from ops.sse_transport_pair import PLAN, save, tunnel
from gateway_delivery import audit, classification, gateway_times
from score import index, load, percentile, rows_from


def read(path):
    return json.loads(path.read_bytes())


def check_plan(job):
    if (job["manifest_sha256"] != DIGEST or read(SCHEDULE / "schedule.json")["sha256"] != DIGEST
            or hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != DIGEST
            or job["modes"] != list(PLAN) or len(job["services"]) != 2):
        raise ValueError("r7p5 manifest or ABBA plan mismatch")
    ids = [job["gateway"], *job["services"]]
    if len(set(ids)) != 3 or not all(re.fullmatch(r"[\w.-]+", x) and x not in (".", "..") for x in ids):
        raise ValueError("Supply three distinct run directory names")


async def replay(directory, mode):
    # Each invocation owns a new SSH session. The replay samples /state on its --endpoint.
    task = asyncio.current_task()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        asyncio.get_running_loop().add_signal_handler(sig, task.cancel)
    async with tunnel(directory, mode) as (ssh, url):
        cmd = [*PY, "client/replay.py", MANIFEST, "--out", directory / "replay",
               "--endpoint", url + "/v1/chat/completions", "--workload", "diagnostic",
               "--clock", "raw", "--model", "qwen", "--timeout", "120",
               "--window-start-s", "30", "--window-duration-s", "60"]
        if ssh.poll() is not None:
            raise RuntimeError(f"SSH exited before replay: {ssh.returncode}")
        with (directory / "replay.log").open("xb") as log:
            child = await asyncio.create_subprocess_exec(*cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            try:
                if await child.wait():
                    raise RuntimeError(f"replay exit {child.returncode}, see replay.log")
            finally:
                if child.returncode is None:
                    child.terminate()
                    await child.wait()


def measure(directory, mode):
    import fcntl
    marker = RUNS / ".timing-active"
    with (RUNS / ".network-io.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with marker.open("x", encoding="utf8") as f:
            print(directory, file=f)
        try:
            initial = directory / "initial-state.jsonl"
            if not observe(initial, 120):
                raise RuntimeError("No idle gateway before replay")
            state = load(initial)[-1]["state"]
            if (state["policy"] != "backlog" or [r["name"] for r in state["replicas"]] != ["main", "aux"]
                    or "diagnostic_arrivals" in state):
                raise RuntimeError("Expected an unstaged main + aux backlog gateway")
            probe(directory / "clock-before.json", 7)
            try:
                asyncio.run(replay(directory, mode))
            finally:
                if (directory / "replay/client-meta.json").exists():
                    observe(directory / "drain.jsonl", 120)
                    probe(directory / "clock-after.json", 7)
        finally:
            if marker.exists() and marker.read_text(encoding="utf8").strip() == str(directory):
                marker.unlink()


def archive(directory):
    # recover.sh takes .network-io.lock itself. Wait for the gateway's next periodic sample.
    time.sleep(1.5)
    with (directory / "recovery.log").open("xb") as log:
        subprocess.run(["bash", "ops/recover.sh"], check=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)


def pair_counts(client, engine, gateway):
    result = audit(client, engine, gateway)
    # Keep a per-request decomposition as well as the standard aggregate.
    selected = index(load(engine / "per-request.jsonl"))
    streams = {(r["request_id"], r["stream_id"]): r for r in rows_from(client / "client.jsonl")
               if r["request_id"] in selected and r["status"] == "success"
               and r.get("stream_id") and len(r["chunks"]) >= 2}
    rows = {rid: dict(request_id=rid, status=s["status"], paired=False) for rid, s in selected.items()}
    totals = Counter()
    for record in rows_from(gateway):
        if record["event"] != "end":
            continue
        item = streams.pop((record["request_id"], record.get("stream_id")), None)
        if not item or not (stamps := gateway_times(record, item)):
            continue
        gate = [b - a for a, b in zip(stamps, stamps[1:])]
        chunks = item["chunks"]
        wsl = [b["at_us"] - a["at_us"] for a, b in zip(chunks, chunks[1:])]
        counts = Counter(classification(a, b) for a, b in zip(gate, wsl))
        totals.update(counts)
        rows[item["request_id"]].update(stream_id=item["stream_id"], paired=True,
            gateway_p95_us=percentile(gate), wsl_p95_us=percentile(wsl),
            classification=classification(percentile(gate), percentile(wsl)),
            individual_gaps={k: counts[k] for k in result["individual_gaps"]})
    if (sum(r["paired"] for r in rows.values()) != result["paired"]
            or totals != Counter(result["individual_gaps"])):
        raise ValueError("Per-stream gap counts differ from the standard audit")
    with (engine / "gap-counts.jsonl").open("w", encoding="utf8") as f:
        for r in rows.values():
            print(json.dumps(r), file=f)
    save(engine / "gateway-delivery.json", result)
    return result


def assemble(directory, job, row):
    client = directory / "replay"
    meta = read(client / "client-meta.json")
    if (meta["manifest_sha256"] != DIGEST or meta["workload"] != "diagnostic" or meta["clock"] != "raw"
            or meta["timeout_s"] != 120 or meta["requests"] != 675 or meta["model"] != "qwen"
            or meta["endpoint"] != f"http://127.0.0.1:{row['port']}/v1/chat/completions"):
        raise ValueError("Unexpected client configuration")
    gateway = RUNS / job["gateway"] / "routes.jsonl"
    services = [RUNS / name for name in job["services"]]
    target = directory / "engine"
    try:
        last = read(directory / "clock-after.json")["probes"][-1]["server_us"]
        if max((r["server_us"] for r in rows_from(gateway)), default=0) < last:
            raise ValueError("Recovered gateway ends before the clock-after probe")
        files = []
        for kind in ("tokens", "steps"):
            files.append("--" + kind)
            for service in services:
                logs = sorted(service.glob(kind + "-*.jsonl"))
                if not logs:
                    raise ValueError(f"Missing {kind} in {service.name}")
                files.extend(logs)
        # Rebuild from raw service and client records; never reuse a stale engine score.
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            engine = Path(tmp) / "engine"
            cmd = [*PY, "eval/assemble.py", MANIFEST, client, "--clock", directory / "clock-before.json",
                   "--clock-after", directory / "clock-after.json", "--gateway-log", gateway, *files,
                   *WINDOW, "--out", engine]
            subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
            result = read(engine / "score.json")
            if (result["planned"] != 450 or result["workload"] != "diagnostic"
                    or result["mapping"] != "monotonic_boundary_probes"):
                raise ValueError("Unexpected window, workload or missing replay probes")
            target.mkdir(exist_ok=True)
            for p in sorted(engine.iterdir(), key=lambda path: path.name == "score.json"):
                p.replace(target / p.name)
    except Exception:
        # Client-only evidence when the server archive is missing. Never impersonate an engine result.
        cmd = [*PY, "eval/score.py", MANIFEST, client, *WINDOW, "--details", directory / "client-details.jsonl"]
        partial = json.loads(subprocess.check_output(cmd, cwd=ROOT))
        save(directory / "client-score.json", partial)
        row.update({k: partial[k] for k in FIELDS if k in partial})
        raise
    row.update({k: result.get(k) for k in FIELDS})
    row["source"] = (target / "score.json").relative_to(ROOT).as_posix()
    counts = pair_counts(client, target, gateway)
    row.update({k: counts[k] for k in ("paired", "wsl_only_over_100ms", "individual_gaps",
                                      "matched_gap_count", "gateway_p95_of_p95_us", "excluded")})


def evaluate(directory, number, mode, job):
    row = dict(number=number, mode=mode, negotiated=False, tunnel_survived=False, planned=450,
               paired=None, wsl_only_over_100ms=None, manifest_sha256=DIGEST,
               source=None, **dict.fromkeys(FIELDS))
    errors = []
    if (directory / "capture-errors.json").exists():
        errors.extend(read(directory / "capture-errors.json"))
    try:
        ssh = read(directory / f"ssh-{mode}.json")
        methods = ssh.get("negotiated", {})
        allowed = {"none"} if mode == "plain" else {"zlib", "zlib@openssh.com"}
        expected_route=read(RUNS/"WSL-route-01/choice.json")["route"]
        row.update(port=ssh["port"], pid=ssh["pid"],route=ssh.get("route"),
                   negotiated=(ssh.get("route_verified") is True and ssh.get("route")==expected_route and
                               all(methods.get(k) in allowed for k in ("server->client", "client->server"))),
                   tunnel_survived=ssh["exit_before_cleanup"] is None and "ready_epoch_ns" in ssh)
        if ssh["side"] != mode or ssh["port"] in (8000, 18000) or not row["negotiated"]:
            raise ValueError("Unverified private SSH tunnel")
        if not row["tunnel_survived"]:
            errors.append(f"SSH stopped during replay, exit {ssh['exit_before_cleanup']}")
        if (directory / "drain.jsonl").is_file():
            row["drain_confirmed"] = load(directory / "drain.jsonl")[-1]["drained"]
        assemble(directory, job, row)
        if row["success"] != row["planned"] or row["paired"] != row["success"]:
            errors.append("Incomplete responses or SSE pairing")
        if not all(row[k] for k in ("matched_engine", "drain_confirmed", "send_valid")):
            errors.append("Engine matching, drain or client dispatch check failed")
    except Exception as exc:
        errors.append(repr(exc))
    if errors:
        row["errors"] = errors
    return row


def execute(out, live):
    job = read(out / "plan.json")
    check_plan(job)
    summary = dict(workload="diagnostic", gateway=job["gateway"], services=job["services"], rounds=[])
    for number, mode in enumerate(PLAN, 1):
        directory = out / f"{number:02}-{mode}"
        if live:
            directory.mkdir()
            errors = []
            try:
                measure(directory, mode)
            except Exception as exc:
                errors.append(f"measure: {exc!r}")
            if (directory / "clock-after.json").is_file():
                try:
                    archive(directory)
                except Exception as exc:
                    errors.append(f"archive: {exc!r}")
            if errors:
                save(directory / "capture-errors.json", errors)
        row = evaluate(directory, number, mode, job)
        summary["rounds"].append(row)
        # The selection record hashes this file. Keep LF and field order identical on Windows and WSL.
        if live or number == len(PLAN):
            raw = (json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
            target = out / "summary.json"
            if not target.exists() or target.read_bytes() != raw:
                (out / "summary.tmp").write_bytes(raw)
                (out / "summary.tmp").replace(target)
        print(json.dumps(row), flush=True)
    return all(r["source"] is not None and r["paired"] is not None for r in summary["rounds"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path)
    mode.add_argument("--recompute", type=Path)
    cli.add_argument("--gateway")
    cli.add_argument("--services", nargs=2, metavar=("EP6", "PP2"))
    a = cli.parse_args()
    out = (a.run or a.recompute).resolve()
    if out.parent != RUNS.resolve():
        cli.error("Specify a direct child of runs/")
    if a.run:
        if not sys.platform.startswith("linux") or "microsoft" not in platform.release().lower():
            cli.error("Live replay requires WSL")
        if not a.gateway or not a.services:
            cli.error("Supply --gateway and --services EP6 PP2")
        job = dict(gateway=a.gateway, services=a.services, modes=list(PLAN), manifest_sha256=DIGEST,
                   workload="diagnostic", schedule=read(SCHEDULE / "schedule.json"), timeout_s=120,
                   lag_limit_ms=20, clock="raw")
        check_plan(job)
        out.mkdir(exist_ok=False)
        save(out / "plan.json", job)
    elif a.gateway or a.services:
        cli.error("Offline recomputation uses plan.json only")
    return execute(out, bool(a.run))


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
