"""Optional B1-K import hook. No torch/vLLM, driver, or .so load at startup."""

import importlib.machinery
import json
import os
from pathlib import Path
import sys
import time

TARGET = "vllm.model_executor.layers.fused_moe.experts.marlin_moe"
_seen = set()


def event(name, reason="", rows=0, capturing=False, **extra):
    """First observation per bucket. Python calls are NOT graph replay counts."""
    pid = os.getpid()
    key = (pid, name, reason, rows, capturing)
    if key in _seen:
        return
    _seen.add(key)
    record = dict(event=name, reason=reason, pid=pid, rows=rows,
                  layout=os.getenv("MOE_LAYOUT"), capturing=capturing,
                  time_ns=time.time_ns(), **extra)
    line = json.dumps(record, sort_keys=True) + "\n"
    root = os.getenv("MOE_EVENT_DIR")
    if root:
        try:
            with (Path(root) / f"kernel-{pid}.jsonl").open("a", encoding="utf8") as f:
                f.write(line)
            return
        except OSError:
            pass
    print("B1_K " + line.rstrip(), file=sys.stderr, flush=True)


def _apply(module):
    if getattr(module, "_b1k_installed", False):
        return
    try:
        from .runtime import attach
        attach(module)
    except Exception as exc:
        event("fallback", "installation", detail=f"{type(exc).__name__}: {exc}")


class _After:
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        self.loader.exec_module(module)
        _apply(module)

    def __getattr__(self, name):
        return getattr(self.loader, name)


class _Find:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec and spec.loader:
            spec.loader = _After(spec.loader)
        return spec


def install():
    """Called from sitecustomize; fork/spawn inherit the environment switch."""
    mode = os.getenv("B1_K", "off")
    if mode == "off":
        return
    if mode not in ("on", "sample") or os.getenv("MOE_LAYOUT") not in ("pp2", "ep6"):
        event("fallback", "mode_or_layout")
        return
    if TARGET in sys.modules:
        _apply(sys.modules[TARGET])
    elif not any(isinstance(f, _Find) for f in sys.meta_path):
        sys.meta_path.insert(0, _Find())
