"""Verify frozen server files against existing local records. No network access."""
import argparse
import ast
import csv
import difflib
import hashlib
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
EXTRA = RUNS / "learning-server-sources-01"
PP = RUNS / "PP-contract-vllm-0001"
FROZEN = RUNS / "frozen-01"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(data, expected, name):
    if sha(data) != expected:
        raise ValueError(f"digest mismatch for {name}")
    return data


def local_wheel():
    original = {n: d for d, n in (s.split() for s in (PP / "installed-files.sha256").read_text().splitlines())}
    for filename in [PP / "installed-vllm-source.tar.gz", RUNS / "S2-native-source/installed-schedulers.tar.gz"]:
        with tarfile.open(filename) as tar:
            for item in tar:
                name = item.name
                if not item.isfile():
                    continue
                if not name.startswith("vllm/") or not name.endswith(".py") or ".." in Path(name).parts:
                    raise ValueError(name)
                content = tar.extractfile(item).read()
                if name in original:
                    checked(content, original[name], name)
                yield name, content, f"{filename.relative_to(ROOT)}!{name}"


def frozen():
    raw = (FROZEN / "contract.json").read_bytes()
    checked(raw, (FROZEN / "contract.sha256").read_text().split()[0], "contract")
    contract = json.loads(raw)
    files = {}
    configs = {"A0":contract["quality_reference"], **contract["variants"], **contract["simple_controls"]}
    for key, cfg in configs.items():
        for name, digest in cfg["remote_sources_sha256"].items():
            if name in files and files[name][0] != digest:
                raise ValueError(f"mixed deployment at {name}")
            files.setdefault(name, (digest, []))[1].append(key)
    return files


def resolve(remote, wheel):
    if "/site-packages/vllm/" in remote:
        name = remote.split("/site-packages/")[1]
        if name in wheel:
            return name, *wheel[name]
        file = EXTRA / name
    elif "/models/Qwen3-30B-A3B-Instruct-2507/" in remote:
        tail = Path(remote).name
        name = "bf16/" + tail
        file = EXTRA / name
        if tail == "config.json" and not file.exists():
            file = Path.home() / "moe-client/tokenizer/config.json"
    elif "/qwen-experts-w4/" in remote:
        name = "w4/" + Path(remote).name
        file = RUNS / "A1-convert-02" / Path(remote).name
    else:
        tail = remote.split("-20261211/", 1)[1]
        name = "project/" + tail
        file = ROOT / tail
        if tail == "cuda/select_wire.py":
            file = RUNS / "deployment-audit-1212/deployed" / tail
    ref = str(file.relative_to(ROOT)) if file.is_relative_to(ROOT) else "~/moe-client/tokenizer/config.json"
    return name, file.read_bytes() if file.is_file() else None, ref


def save_once(path, content):
    if path.exists():
        checked(path.read_bytes(),sha(content),path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(content)


def route_example():
    experts0 = None
    rows = []
    for run in ("A1-ep8", "A2-ep7", "A3-ep6"):
        src = RUNS / (run + "-routes-01-request")
        hist = json.loads((src / "hist.json").read_bytes())
        owners = json.loads((src / "audit.json").read_bytes())["owners"]
        experts = hist["token_0_layer_0_experts"]
        if experts0 is None:
            experts0 = experts
        if experts != experts0 or len(set(experts)) != 8 or hist["token_0_id"] != 151644:
            raise ValueError("unmatched first-token route")
        assignments = {e: (o["rank"], o["physical"]) for o in owners for e in o["expert_ids"]}
        if set(assignments) != set(range(128)) or sum(len(o["expert_ids"]) for o in owners) != 128:
            raise ValueError("incomplete or duplicated expert owner")
        for pos, e in enumerate(experts):
            rank, gpu = assignments[e]
            if rank != hist["token_0_layer_0_owners"][pos]:
                raise ValueError("different expert placement")
            rows.append([src.name,hist["request_id"],151644,0,pos,e,rank,gpu])
    return [["run","request_id","token_id","layer","slot","expert","rank","physical_gpu"],*rows]


def event_diff(bundle):
    """Recreate TraceLoader's base source changes without installing or importing vLLM."""
    hook = bundle["project/engine/sitecustomize.py"].decode()
    node, = [a.value for a in ast.parse(hook).body if isinstance(a,ast.Assign)
             and any(isinstance(k,ast.Name) and k.id == "PATCHES" for k in a.targets)]
    lines = []
    for module, changes in ast.literal_eval(node).items():
        path = module.replace(".", "/") + ".py"
        before = after = bundle[path].decode()
        for marker, addition in changes:
            if after.count(marker) != 1:
                raise ValueError(f"ambiguous vLLM trace point in {path}")
            after = after.replace(marker,addition+marker)
        compile(after,path,"exec")
        lines.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),
                                        "installed/"+path,"with-events/"+path))
    (ROOT/"report/vllm-event-hooks.diff").write_text("".join(lines),encoding="utf8")


def export(target=None):
    wheel = {n:(raw,ref) for n,raw,ref in local_wheel()}
    files = frozen()
    table = [["status","record","sha256","size_bytes","configurations","local_source","server_source"]]
    bundle = {}
    missing = []
    for remote, (digest, configs) in sorted(files.items()):
        name, raw, source = resolve(remote, wheel)
        if raw is None:
            missing.append(name)
        else:
            checked(raw,digest,source)
            bundle[name] = raw
        table.append(["missing" if raw is None else "verified",name,digest,len(raw) if raw else "",
                      ",".join(configs),source,remote])
    for name,(raw,ref) in wheel.items():
        if name not in bundle:
            bundle[name] = raw
            table.append(["development",name,sha(raw),len(raw),"PP-contract-vllm-0001",ref,""])
    event_diff(bundle)
    receipt = EXTRA / "supplement.json"
    if receipt.is_file():
        for name, rec in json.loads(receipt.read_bytes())["files"].items():
            if name in bundle:
                checked(bundle[name],rec["sha256"],name)
                continue
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(name)
            file = EXTRA / name
            raw = checked(file.read_bytes(),rec["sha256"],name)
            bundle[name] = raw
            table.append(["supplement",name,sha(raw),len(raw),"",str(file.relative_to(ROOT)),rec["source"]])
    for name,rows in [("server-source-coverage.csv",table), ("first-token-owners.csv",route_example())]:
        with (ROOT / "report" / name).open("w",encoding="utf-8-sig",newline="") as f:
            csv.writer(f,lineterminator="\n").writerows(rows)
    if target:
        target = target.expanduser().resolve()
        if (target / "workspace").is_symlink() and (target / "workspace").resolve() != ROOT:
            raise ValueError("different workspace at destination")
        for name,raw in bundle.items():
            save_once(target / "sources" / name,raw)
        if not (target / "workspace").exists():
            (target / "workspace").symlink_to(ROOT,target_is_directory=True)
        for name, relative in [("README.md","report/离线学习资料.md"),
                               ("coverage.csv","report/server-source-coverage.csv"),
                               ("first-token.csv","report/first-token-owners.csv")]:
            link = target / name
            expect = ROOT / relative
            if not link.exists() and not link.is_symlink():
                link.symlink_to(expect)
            elif link.resolve() != expect:
                raise ValueError(f"unrelated link at {link}")
        sums = "".join(f"{sha(raw)}  sources/{name}\n" for name,raw in sorted(bundle.items()))
        (target / "sources.sha256").write_text(sums,encoding="utf8")
    print(f"{len(files)-len(missing)}/{len(files)} sealed server files verified. "
          f"{len(bundle)} study files. Missing: {missing}. Rechecked 24 expert placements.")
    return missing


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--linux-dir",type=Path)
    cli.add_argument("--require-all",action="store_true")
    args = cli.parse_args()
    if export(args.linux_dir) and args.require_all:
        raise SystemExit(1)
