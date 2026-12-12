#!/usr/bin/env bash
set -euo pipefail
dir="${1:-$HOME/moe-client/data}"
mkdir -p "$dir"
cd "$dir"
rev=5e628be450b7e67fb7ae6e201bd6d8f7056f7672
sha=cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64
check_zip() { echo "$sha  $1" | sha256sum --check --status; }
if ! check_zip data.zip 2>/dev/null; then
  for host in hf-mirror.com huggingface.co; do
    if curl -fsSL --retry 2 --connect-timeout 8 --speed-time 40 --speed-limit 16384 -C - \
        -o data.zip.part "https://$host/datasets/zai-org/LongBench/resolve/$rev/data.zip"; then
      if check_zip data.zip.part; then mv data.zip.part data.zip; break; fi
      # The server completed the transfer but it did not match the official archive.
      mv data.zip.part "data.zip.invalid.$(date +%s)"
    fi
  done
fi
check_zip data.zip
python3 - <<'PY'
import json
from pathlib import Path
from zipfile import ZipFile
with ZipFile("data.zip") as archive:
    entries = [p for p in archive.namelist() if Path(p).name == "multifieldqa_zh.jsonl"]
    if len(entries) != 1:
        raise RuntimeError(f"Expected one MultiFieldQA-zh entry, found {entries}")
    data = archive.read(entries[0])
rows = [json.loads(line) for line in data.splitlines() if line.strip()]
if not rows or not all({"context", "input", "answers"} <= r.keys() for r in rows):
    raise RuntimeError("Unexpected dataset format")
target = Path("multifieldqa_zh.jsonl")
target.write_bytes(data)
print(f"{len(rows)} verified rows -> {target.resolve()}")
PY
