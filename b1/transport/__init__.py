"""B1-C. Imported by sitecustomize, including in processes without a GPU."""
import importlib.abc
import importlib.machinery
import os
import sys


def _patch(module):
    cls = module.BoundaryWorker
    if getattr(cls, "_b1_transport_patch", False):
        return
    original = cls.compile_or_warm_up_model

    def after_warmup(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if not getattr(self, "_b1_transport_ready", False):
            from .runtime import attach
            attach(self, module.get_pp_group(), module.get_tp_group())
            self._b1_transport_ready = True
        return result

    cls.compile_or_warm_up_model = after_warmup
    cls._b1_transport_patch = True


class _Loader(importlib.machinery.SourceFileLoader):
    def exec_module(self, module):
        super().exec_module(module)
        _patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "moe_pp_worker":
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is not None and spec.origin:
                spec.loader = _Loader(fullname, spec.origin)
            return spec
        return None


def install():
    """Only watch the existing PP2 worker. No torch/vLLM import at startup."""
    mode = os.getenv("B1_PP_TRANSPORT", "off")
    if mode == "off" or os.getenv("MOE_LAYOUT") != "pp2":
        return
    if mode not in ("fixed", "valid", "trace", "deferred", "deferred_valid"):
        raise ValueError("unknown B1_PP_TRANSPORT")
    if "moe_pp_worker" in sys.modules:
        _patch(sys.modules["moe_pp_worker"])
    elif not any(isinstance(x, _Finder) for x in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
