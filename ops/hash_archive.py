"""Create or verify an ordered SHA-256 manifest for a recovered measurement."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile


def digest(path):
    sha=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):
            sha.update(block)
    return sha.hexdigest()


def main(a):
    base=a.directory.resolve(strict=True)
    sums=base/"archive.sha256"
    if a.verify:
        files=0
        for line in sums.read_text(encoding="utf8").splitlines():
            want,name=line.split("  ",1)
            target=(base/name).resolve(strict=True)
            if not target.is_relative_to(base) or digest(target)!=want:
                raise ValueError(f"archive mismatch: {name}")
            files+=1
        print(f"{files} files verified in {base.name}")
        return
    paths=sorted(p for p in base.rglob("*") if p.is_file() and p!=sums)
    rows=[]
    for path in paths:
        stat=path.stat()
        hexdigest=digest(path)
        after=path.stat()
        if (stat.st_size,stat.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
            raise RuntimeError(f"file is still changing: {path}")
        rows.append(f"{hexdigest}  {path.relative_to(base).as_posix()}\n")
    with tempfile.NamedTemporaryFile(dir=base,mode="w",encoding="utf8",newline="\n",delete=False) as tmp:
        tmp.writelines(rows)
    os.replace(tmp.name,sums)
    print(f"{len(paths)} files indexed in {base.name}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--verify",action="store_true")
    main(p.parse_args())
