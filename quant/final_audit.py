"""Rehash an exported checkpoint and its dense tensors after conversion."""
import hashlib
import json
import sys
from pathlib import Path
from audit import verify

src, export, out = map(Path,sys.argv[1:])
stored=json.loads((export/"conversion.json").read_text())
entries={}
for path in sorted(export.iterdir()):
    if path.is_file():
        with path.open("rb") as reader:
            digest=hashlib.file_digest(reader,"sha256").hexdigest()
        if path.name in stored["shards"]:
            assert digest==stored["shards"][path.name]["sha256"],path.name
        entries[path.name]=digest
assert all(name in entries for name in stored["shards"])
report=verify(src,export)
report["file_sha256"]=entries
out.write_text(json.dumps(report,indent=2))
