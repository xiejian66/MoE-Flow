"""Publish a complete immutable file on the local WSL/NTFS volume."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import json


def publish(path: Path, content: bytes):
    """Atomic create. A matching replay is safe, a conflicting one is fatal."""
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent, prefix=".writing-", delete=False) as file:
            tmp = Path(file.name)
            try:
                file.write(content)
                file.flush()
                os.fsync(file.fileno())
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
        finally:
            tmp.unlink(missing_ok=True)
    if path.read_bytes() != content:
        raise ValueError(f"saved evidence differs from this invocation: {path}")


def append_attempt(journal, row):
    """The exclusive queue owner can publish a new short journal in one rename."""
    before = journal.read_bytes() if journal.exists() else b""
    if before and not before.endswith(b"\n"):
        raise ValueError(f"incomplete prior journal: {journal}")
    with NamedTemporaryFile(dir=journal.parent, prefix=".journal-", delete=False) as file:
        tmp = Path(file.name)
        file.write(before)
        file.write((json.dumps(row) + "\n").encode())
        file.flush()
        os.fsync(file.fileno())
    try:
        os.replace(tmp, journal)
    finally:
        tmp.unlink(missing_ok=True)
