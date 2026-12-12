"""Archive the original local QA and tokenizer bytes after selection is frozen."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from manifest import DEFAULT, ROOT, digest


def archive(contract, source, destination):
    frozen = json.loads(contract.read_bytes())
    if not all(frozen.get(k) for k in ("selection_sha256", "sealed_at_utc", "manifests")):
        raise ValueError("expected a bound experiment contract")
    model = json.loads((ROOT/"setup/model-manifest.json").read_bytes())
    model_files = {r["name"]:r for r in model["files"]}
    zip_path = source/"data/data.zip"
    zip_sha = "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
    if digest(zip_path) != zip_sha:
        raise ValueError("source archive differs from setup/fetch-client.sh")
    with ZipFile(zip_path) as data:
        names = [name for name in data.namelist() if Path(name).name == "multifieldqa_zh.jsonl"]
        if len(names) != 1:
            raise ValueError("unable to identify original Chinese QA member")
        qa_sha = hashlib.sha256(data.read(names[0])).hexdigest()
    qa_rev = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
    inputs = [("data/multifieldqa_zh.jsonl", qa_sha,
              f"https://huggingface.co/datasets/zai-org/LongBench/resolve/{qa_rev}/data.zip")]
    for name in ("tokenizer.json", "tokenizer_config.json"):
        inputs.append((f"tokenizer/{name}", model_files[name]["sha256"],
                      f"https://huggingface.co/{model['repo']}/resolve/{model['hf']}/{name}"))
    if {rel:expected for rel,expected,_ in inputs} != frozen.get("client_data_sha256"):
        raise ValueError("source corpus or tokenizer differs from the bound experiment contract")
    records = []
    for rel, expected, url in inputs:
        raw = (source/rel).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"mismatched local source {rel}")
        target = destination/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if digest(target) != expected:
                raise ValueError(f"unexpected existing archive bytes {rel}")
        else:
            with target.open("xb") as handle:
                handle.write(raw)
        records.append(dict(path=rel, sha256=expected, bytes=len(raw), source=url))
    provenance = dict(contract_sha256=digest(contract), files=records,
                      qa_zip_sha256=zip_sha, qa_member=names[0], model_manifest="setup/model-manifest.json",
                      chat_template="tokenizer/tokenizer_config.json#chat_template")
    (destination/"sources.json").write_text(json.dumps(provenance, indent=2)+"\n", encoding="utf8")
    print(json.dumps(provenance))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=ROOT/"data/offline-client")
    options = parser.parse_args()
    archive(options.contract, options.source, options.out)
