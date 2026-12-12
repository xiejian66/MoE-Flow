import hashlib
import json
from pathlib import Path
src = Path("/workspace/moe/models/Qwen3-30B-A3B-Instruct-2507")
manifest = json.loads(Path("setup/model-manifest.json").read_text())
for item in manifest["files"]:
    p = src / item["name"]
    with p.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    print(actual, p.name, actual == item["sha256"] and p.stat().st_size == item["size"], flush=True)
    assert actual == item["sha256"] and p.stat().st_size == item["size"]
