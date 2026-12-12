"""Fetch the pinned BF16 checkpoint into one directory. Linux, Python 3.10+, curl."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def fetch(item, directory, manifest):
    final = directory / item["name"]
    part = final.with_suffix(final.suffix + ".part")
    size = item["size"]
    expected = item["sha256"]
    if final.exists():
        if final.stat().st_size == size and digest(final) == expected:
            print("verified", final.name, flush=True)
            return
        raise RuntimeError(f"Existing file failed verification: {final}")

    repo = manifest["repo"]
    urls = []
    if item["ms_matches"]:
        urls.append(f"https://modelscope.cn/models/{repo}/resolve/{manifest['ms']}/{final.name}")
    urls.append(f"https://huggingface.co/{repo}/resolve/{manifest['hf']}/{final.name}")
    for url in urls:
        if part.exists() and part.stat().st_size > size:
            raise RuntimeError(f"Oversized partial file: {part}")
        if not part.exists() or part.stat().st_size < size:
            result = subprocess.run([
                "curl", "--fail", "--location", "--silent", "--show-error",
                "--retry", "3", "--retry-delay", "2", "--connect-timeout", "10",
                "--speed-limit", "16384", "--speed-time", "45",
                "--continue-at", "-", "--output", str(part), url,
            ])
            if result.returncode:
                continue
        if part.stat().st_size == size and digest(part) == expected:
            part.replace(final)
            print("downloaded and verified", final.name, flush=True)
            return
        if part.stat().st_size >= size:
            part.unlink()  # Only discard a corrupt, downloader-owned partial.
    raise RuntimeError(f"Download incomplete: {final.name}. Rerun to resume.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 17), default=4)
    parser.add_argument("--only", help="Fetch a single manifest entry, for a smoke test")
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("model-manifest.json").read_text())
    files = [f for f in manifest["files"] if not args.only or f["name"] == args.only]
    if not files:
        parser.error("Unknown manifest entry")
    args.directory.mkdir(parents=True, exist_ok=True)
    with (args.directory / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(lambda item: fetch(item, args.directory, manifest), files))
    print(f"OK: {len(files)} files, {sum(f['size'] for f in files):,} bytes")


if __name__ == "__main__":
    main()
