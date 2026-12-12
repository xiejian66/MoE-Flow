"""Seal a selection on development/validation, then build the held-out load manifests from WSL."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

from layout import ENGINE, GATE, ROOT, W4, remote
from heldout_service import PROTOCOL, bind_workloads
from evidence_io import publish


LOCAL = (
    "client/clock_probe.py client/drain.py client/formal.py client/manifest.py client/replay.py "
    "client/steady.py eval/assemble.py eval/score.py eval/window_bounds.py eval/full_quality.py "
    "eval/nll.py eval/quality.py eval/pairs.py eval/kv_baseline.py eval/transport_audit.py eval/gateway_delivery.py "
    "analysis/paired_results.py analysis/admission_effect.py analysis/queue_samples.py analysis/burst_recovery.py ops/heldout_service.py "
    "moe-ep-topology-study/high-concurrency/build_arrivals.py data/AzureLLMInferenceTrace_conv.csv "
    "moe-ep-topology-study/high-concurrency/measure_decode_progress.py ops/layout.py ops/paired_rounds.py "
    "ops/select_variants.py ops/freeze_contract.py ops/frozen_run.py client/archive_inputs.py "
    "ops/evidence_io.py ops/prepare_frozen.py ops/after_development.sh "
    "ops/transport_mode.py ops/model_transport_pair.py ops/sse_transport_pair.py ops/admission_pair.py "
    "ops/route_pair.py ops/check_ssh_path.py ops/cadence_pair.py runs/WSL-route-protocol/registration.json "
    "runs/WSL-route-01/choice.json runs/WSL-route-01/summary.json "
    "ops/s2_recheck.py runs/S2-ep6-protocol/recheck.json runs/server-budget-1212/registration.json "
    "ops/budget_run.py "
    "runs/WSL-model-transport-protocol/registration.json runs/WSL-model-transport-01/choice.json "
    "eval/frozen_pair.py ops/clock_sync.py ops/recover.sh ops/remote.sh ops/rsync-ssh.sh "
    "ops/tunnel.sh ops/start-gateway.sh ops/stop-gateway.sh gateway/serve.py setup/model-manifest.json "
    "runs/development-contract.json runs/high-load-repeat-protocol.json "
    "ops/b4_recovery.py runs/B4-protocol/transport-recheck.json "
    "runs/B4-static-raw-k256-pressure-01/engine/transport-audit.json "
    "runs/B4-static-raw-k256-pressure-01/ssh-reconnect.log "
    "runs/B4-static-raw-r7p5-pressure-01/engine/score.json "
    "runs/client-input-v1/wsl-requirements.txt setup/fetch-client.sh setup/prepare-env.sh"
).split()

CLIENT_DATA = ("data/multifieldqa_zh.jsonl", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json")
QUALITY = {"input_cap": 4096, "output_cap": 128, "rps": 1.0, "timeout": 120, "quality_retries": 2}
BF16 = "/workspace/moe/models/Qwen3-30B-A3B-Instruct-2507"


def client_data():
    base = Path(os.environ.get("MOE_CLIENT_HOME", Path.home() / "moe-client"))
    return {name: sha(base/name) for name in CLIENT_DATA}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    publish(path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf8"))
    print(f"{sha(path)}  {path}")


def deployed_files(cfg):
    paths = {f"{GATE}/gateway/serve.py", f"{GATE}/ops/start-gateway.sh", f"{GATE}/ops/stop-gateway.sh",
             *(f"{ENGINE}/{name}" for name in ("launch/serve.sh","launch/stop.sh","launch/observe.sh",
                "engine/sitecustomize.py","engine/moe_events.py","engine/startup_probe.py"))}
    wheel = "/workspace/moe/venv/lib/python3.12/site-packages/vllm"
    paths.update(f"{wheel}/{name}.py" for name in ("distributed/parallel_state", "distributed/utils",
                 "v1/worker/gpu_worker", "v1/core/sched/scheduler", "v1/core/sched/async_scheduler",
                 "v1/engine/output_processor", "model_executor/layers/fused_moe/expert_map_manager"))
    model = cfg.get("model") or (BF16 if cfg["layout"] == "A0" else W4)
    paths.update((model+"/config.json", model+"/model.safetensors.index.json"))
    if "calibration" in cfg:
        paths.add(str(Path(GATE) / cfg["calibration"]))
    for override in [{}, *cfg.get("group_env", {}).values()]:
        env = {**cfg.get("env", {}), **override}
        if env.get("MOE_PP_MODE"):
            paths.update(f"{ENGINE}/cuda/{p}" for p in ("moe_pp_worker.py","pp_codec.py","select_wire.py"))
        if env.get("MOE_PP_MODE") not in (None, "native"):
            lib = "libboundary_rows.so" if env.get("MOE_PP_BACKEND") == "bitmap" else "libboundary.so"
            paths.add(f"{ENGINE}/cuda/{lib}")
        if env.get("MOE_SCHEDULER_CLS"):
            paths.add(f"{ENGINE}/scheduler/deadline.py")
        for key in ("MOE_S2_COSTS", "MOE_PP_POLICY"):
            if env.get(key):
                paths.add(env[key])
    return paths


def verify_weights(configs):
    weights = {cfg.get("model") or W4 for cfg in configs.values()}
    verified = {}
    for model in sorted(weights):
        if model == BF16:
            source = "setup/model-manifest.json"
            rows = json.loads((ROOT/source).read_bytes())["files"]
            expected = {r["name"]: r["sha256"] for r in rows if r["name"].endswith(".safetensors")}
        else:
            source = {W4: "runs/A1-convert-02/conversion.json",
                      W4+"-mse": "runs/Q1-mse-full-01/conversion.json"}[model]
            rows = json.loads((ROOT/source).read_bytes())["shards"]
            expected = {name: r["sha256"] for name,r in rows.items()}
        if not expected:
            raise ValueError(f"missing checkpoint shard digests for {model}")
        output = remote(f"cd {shlex.quote(model)} && sha256sum -- " + shlex.join(sorted(expected)), retry_safe=True)
        actual = {name: digest for digest,name in (line.split("  ",1) for line in output.splitlines())}
        if actual != expected:
            raise ValueError(f"checkpoint does not match its audited shards: {model}")
        verified[model] = dict(source=source, source_sha256=sha(ROOT/source), shards=actual)
    return verified


def seal(args):
    choice = json.loads(args.choice.read_bytes())
    choice["choice_sha256"] = sha(args.choice)
    configs = {**choice["variants"], **choice.get("simple_controls", {})}
    if set(choice["variants"]) != {"A1","A2","B"} or "A3" not in configs:
        raise ValueError("the primary selection requires A1, A2, B and the registered EP6 control")
    reference = choice["quality_reference"]
    if reference.get("layout") != "A0" or reference.get("model") != BF16:
        raise ValueError("quality reference must identify the original BF16 EP8 model")
    configs["A0"] = reference
    if (choice["duration_s"] != 620 or choice["primary_rps"] != 2.5 or not choice["selection_evidence"]
            or choice["start_s"] <= 0 or choice["timeout_s"] <= 0):
        raise ValueError("selection does not match the registered evaluation")
    choice["local_sources_sha256"] = {name: sha(ROOT/name) for name in LOCAL}
    if choice.get("quality_protocol", QUALITY) != QUALITY:
        raise ValueError("quality protocol differs from the registered evaluation")
    choice["quality_protocol"] = QUALITY
    challenges = json.loads((ROOT/"runs/high-load-repeat-protocol.json").read_bytes())
    extension = json.loads((ROOT/"runs/WSL-model-transport-protocol/registration.json").read_bytes())["extension"]
    for field in ("rates", "order"):
        challenges[field].extend(extension[field])
    challenges["extension_scope"] = extension["scope"]
    extra = choice["extra_high_control"]
    added = [i for i,rate in enumerate(challenges["rates"]) if rate == extra["rate"]]
    if len(added) != len(extra["positions"]) or extra["label"] != "B4" or "B4" not in configs:
        raise ValueError("the additional B4 control is not aligned with the registered pairs")
    for i,position in zip(added, extra["positions"]):
        order=challenges["order"][i]
        order.insert(0 if position == "before" else len(order), "B4")
    choice["high_load_repeats"] = challenges
    choice["supplementary_workload_protocol"] = PROTOCOL
    choice["client_data_sha256"] = client_data()
    choice["selection_evidence_sha256"] = {name: sha(ROOT/name) for name in choice["selection_evidence"]}
    names = sorted(set().union(*(deployed_files(cfg) for cfg in configs.values())))
    deployed = {}
    for line in remote("sha256sum -- " + shlex.join(names), retry_safe=True).splitlines():
        digest, name = line.split("  ",1)
        deployed[name] = digest
    for source in ("gateway/serve.py", "ops/start-gateway.sh"):
        local = (ROOT/source).read_bytes().replace(b"\r\n",b"\n")
        if hashlib.sha256(local).hexdigest() != deployed[f"{GATE}/{source}"]:
            raise ValueError(f"next gateway launch would change the deployed source: {source}")
    wire = f"{ENGINE}/cuda/select_wire.py"
    if wire in deployed and sha(ROOT/"runs/deployment-audit-1212/deployed/cuda/select_wire.py") != deployed[wire]:
        raise ValueError("deployed PP shape selector differs from the archived worker dependency")
    for cfg in configs.values():
        cfg["remote_sources_sha256"] = {name: deployed[name] for name in sorted(deployed_files(cfg))}
    choice["verified_weights"] = verify_weights(configs)
    choice["code_commit"] = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    choice["sealed_at_utc"] = datetime.now(timezone.utc).isoformat()
    save(args.out, choice)


def bind(args):
    if sha(args.selection) != args.sha256:
        raise ValueError("frozen selection digest mismatch")
    contract = json.loads(args.selection.read_bytes())
    if client_data() != contract["client_data_sha256"]:
        raise ValueError("WSL corpus or tokenizer changed after selection")
    for name, digest in contract["local_sources_sha256"].items():
        if sha(ROOT/name) != digest:
            raise ValueError(f"measurement sources changed after selection: {name}")
    manifests = []
    # The target number in the file name describes the input schedule only.
    # Every actual concurrency level is scored from committed token timestamps.
    profiles = [(64, contract["primary_rps"]), (128, 5), (256, 10)]
    if 7.5 in contract["high_load_repeats"]["rates"]:
        profiles.append((192, 7.5))
    for k, rate in profiles:
        directory = args.out.parent / f"holdout-k{k}"
        if not directory.exists():
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=args.out.parent) as tmp:
                prepared = Path(tmp)/"schedule"
                subprocess.run([sys.executable, ROOT/"client/steady.py", "--split","holdout", "--target-k",str(k),
                                "--rate",str(rate), "--warmup-s",str(contract["start_s"]),
                                "--duration-s",str(contract["duration_s"]), "--out",prepared], check=True)
                prepared.rename(directory)
        schedule = json.loads((directory/"schedule.json").read_bytes())
        manifest = directory/"manifest.jsonl"
        if (schedule["split"] != "holdout" or schedule["offered_rate"] != rate or schedule["target_k"] != k
                or schedule["warmup_s"] != contract["start_s"] or schedule["window_duration_s"] != contract["duration_s"]
                or schedule["sha256"] != sha(manifest)):
            raise ValueError(f"held-out workload differs from selection: {directory}")
        manifests.append(dict(path=manifest.resolve().relative_to(ROOT).as_posix(),
                              sha256=schedule["sha256"], offered_rps=rate))
    if contract["supplementary_workload_protocol"] != PROTOCOL:
        raise ValueError("supplementary protocol changed after selection")
    supplementary = bind_workloads(args.out.parent/"holdout-service", args.sha256)
    by_rate = {item["offered_rps"]: item for item in manifests}
    challenges = [by_rate[rate] for rate in contract["high_load_repeats"]["rates"]]
    contract.update(selection_sha256=args.sha256, manifests=[manifests[0]] * 3, challenge_manifests=challenges,
                    supplementary_manifests=supplementary)
    save(args.out, contract)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    choose = sub.add_parser("seal")
    choose.add_argument("choice", type=Path)
    choose.add_argument("--out", type=Path, required=True)
    load = sub.add_parser("bind")
    load.add_argument("selection", type=Path)
    load.add_argument("--sha256", required=True)
    load.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    (seal if args.command == "seal" else bind)(args)
