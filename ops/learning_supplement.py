"""Fill missing study files from an idle link. No GPU calls, log scans or weight reads."""
import argparse
from datetime import datetime, timezone
import fcntl
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
sys.path.insert(0,str(ROOT/"analysis"))
from learning_sources import EXTRA, FROZEN, checked, frozen, local_wheel, resolve, save_once, sha


VLLM = "/workspace/moe/venv/lib/python3.12/site-packages/vllm/"
MODEL = "/workspace/moe/models/Qwen3-30B-A3B-Instruct-2507/"
ADDITIONAL = (
    "model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_wna16.py",
    "model_executor/layers/quantization/utils/marlin_utils.py",
    "model_executor/layers/fused_moe/layer.py",
    "model_executor/layers/fused_moe/router/fused_topk_router.py",
    "model_executor/layers/fused_moe/router/grouped_topk_router.py",
    "v1/core/kv_cache_manager.py", "v1/core/block_pool.py", "v1/core/sched/output.py",
    "v1/attention/backends/triton_attn.py", "v1/attention/backends/flash_attn.py",
    "v1/worker/gpu_model_runner.py", "v1/engine/core.py",
    "distributed/device_communicators/cuda_communicator.py",
    "distributed/device_communicators/pynccl.py", "scalar_type.py",
)

# Standard library only. Never import the serving framework, walk user directories,
# read environment variables or return command lines, package URLs or credentials.
READER = r'''
import hashlib, json, pathlib, re, sys, tarfile, io
items = json.loads(sys.stdin.buffer.read())
data = {}
for name,source in items.items():
    p = pathlib.Path(source)
    if p.is_file() and not p.is_symlink() and p.stat().st_size <= 2_000_000:
        data[name] = p.read_bytes()
root = pathlib.Path("/workspace/moe/venv/lib/python3.12/site-packages")
packages = sorted(p.name[:-10] for p in root.glob("*.dist-info")
                  if re.fullmatch(r"[a-zA-Z0-9_+.-]+\.dist-info",p.name))
data["environment/distributions.txt"] = ("\n".join(packages)+"\n").encode()
assert sum(map(len, data.values())) <= 6_000_000
data["receipt.json"] = json.dumps({k:hashlib.sha256(b).hexdigest() for k,b in data.items()}).encode()
archive=io.BytesIO()
with tarfile.open(fileobj=archive,mode="w:gz",compresslevel=2) as tar:
    for k,b in data.items():
        f=tarfile.TarInfo(k)
        f.size=len(b)
        tar.addfile(f,io.BytesIO(b))
sys.stdout.buffer.write(archive.getvalue())
'''


def plan():
    wheel = {n:(b,r) for n,b,r in local_wheel()}
    requests = {}
    expected = {}
    for remote, (digest, _) in frozen().items():
        name, raw, _ = resolve(remote,wheel)
        if raw is None:
            if not (remote.startswith(VLLM) or remote.startswith(MODEL)):
                raise ValueError("missing project source")
            requests[name] = remote
            expected[name] = digest
        else:
            checked(raw,digest,name)
    manifest = json.loads((ROOT/"setup/model-manifest.json").read_bytes())
    for entry in manifest["files"]:
        if entry["name"] == "LICENSE" and not (EXTRA/"bf16/LICENSE").is_file():
            requests["bf16/LICENSE"] = MODEL+"LICENSE"
            expected["bf16/LICENSE"] = entry["sha256"]
    for file in ADDITIONAL:
        name = "vllm/"+file
        if name not in wheel and not (EXTRA/name).is_file():
            requests[name] = VLLM+file
    if "vllm/scalar_type.py" in requests:
        expected["vllm/scalar_type.py"] = json.loads(
            (RUNS/"W4-native-marlin-symbols-01/summary.json").read_bytes())["installed_source_sha256"]
    return requests,expected


def pull():
    import shlex
    receipt = EXTRA/"supplement.json"
    if receipt.is_file():
        for name,row in json.loads(receipt.read_bytes())["files"].items():
            checked((EXTRA/name).read_bytes(),row["sha256"],name)
        print("Previously collected files verified locally")
        return
    requests, expected = plan()
    if not requests:
        return
    deadline = datetime.fromisoformat(json.loads((FROZEN/"contract.json").read_bytes())["server_budget"]["server_until"])
    with (RUNS/".network-io.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Network already reserved. Nothing transferred.")
        if (RUNS/".timing-active").exists() or (deadline-datetime.now(timezone.utc)).total_seconds() < 120:
            raise SystemExit("Timing active or time reserved for final retrieval. Nothing transferred.")
        start = datetime.now().astimezone()
        cmd = shlex.join(["/usr/bin/python3","-I","-S","-B","-c",READER])
        try:
            res = subprocess.run(["bash","ops/remote.sh",cmd],cwd=ROOT,
                                 input=json.dumps(requests).encode(),capture_output=True,timeout=26)
        except subprocess.TimeoutExpired:
            raise SystemExit("Source copy timed out. No local writes.") from None
        stop = datetime.now().astimezone()
        if res.returncode:
            raise SystemExit(f"Remote reader returned {res.returncode}. No local writes.")
    payload = {}
    with tarfile.open(fileobj=io.BytesIO(res.stdout),mode="r:gz") as tar:
        for entry in tar:
            if (not entry.isfile() or entry.name in payload or entry.size > 2_000_000 or
                    entry.name not in {*requests,"environment/distributions.txt","receipt.json"} or
                    ".." in Path(entry.name).parts or Path(entry.name).is_absolute()):
                raise ValueError("unexpected entry")
            payload[entry.name] = tar.extractfile(entry).read()
    remote = json.loads(payload.pop("receipt.json"))
    if set(remote) != set(payload) or not set(expected) <= set(payload):
        raise ValueError("incomplete source transfer")
    report = dict(start=start.isoformat(), stop=stop.isoformat(), compressed_bytes=len(res.stdout),
                  absent=sorted(set(requests)-set(payload)), files={})
    for name, raw in payload.items():
        checked(raw,remote[name],name)
        if name in expected:
            checked(raw,expected[name],name)
        report["files"][name] = dict(sha256=sha(raw), size=len(raw),
                                      source=requests.get(name,"installed .dist-info directory names only"))
    for name, raw in payload.items():
        save_once(EXTRA/name,raw)
    save_once(receipt,(json.dumps(report,indent=2)+"\n").encode())
    print(start.isoformat(),stop.isoformat(),len(payload),"entries",len(res.stdout),"bytes",report["absent"])


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collect",action="store_true",help="explicitly allow one transfer outside all timed runs")
    if cli.parse_args().collect:
        pull()
    else:
        files,expected=plan()
        print("Local plan only.",len(files),"candidate files. Pinned:",list(expected))
