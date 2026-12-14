"""Opt-in acquisition of local W4 replay inputs, never for measured traffic."""

import functools
import inspect
import os
from pathlib import Path

from . import event
from .runtime import LAYOUTS, allowed_rows


def sampler(mm, torch, layout):
    if os.getenv("MOE_EAGER") != "1":
        raise ValueError("sample requires MOE_EAGER=1")
    root = Path(os.environ["MOE_EVENT_DIR"])
    rows = allowed_rows()
    original = mm.fused_marlin_moe
    sig = inspect.signature(original)
    done = False
    layers = {}
    wanted = int(os.environ.get("B1_K_LAYER", "0"))
    if not 0 <= wanted < (24 if layout == "pp2" else 48):
        raise ValueError("B1_K_LAYER is the local layer ordinal")

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        nonlocal done
        if not done and not torch.compiler.is_compiling() and not torch.cuda.is_current_stream_capturing():
            call = sig.bind(*args, **kwargs)
            call.apply_defaults()
            p = call.arguments
            layer = layers.setdefault(p["w1"].data_ptr(), len(layers))
            m = p["hidden_states"].shape[0]
            if (layer == wanted and m in rows and p["w2"].shape[0] in LAYOUTS[layout]
                    and p["quant_type_id"] == mm.scalar_types.uint4b8.id
                    and p["activation"] == mm.MoEActivation.SILU
                    and not p["apply_router_weight_on_input"]
                    and p["mul_topk_weights_in_gemm2"]
                    and all(p[k] is None for k in ("bias1", "bias2", "global_scale1",
                                                   "global_scale2", "w1_zeros", "w2_zeros"))
                    and (root / "kernel.arm").is_file()):
                done = True
                path = root / f"kernel-{os.getpid()}-layer{layer}.pt"
                try:
                    # Copy only the requested views, not the whole workspace.
                    keys = ("hidden_states", "w1", "w2", "w1_scale", "w2_scale",
                            "topk_ids", "topk_weights", "expert_map")
                    data = {k: (None if p[k] is None else p[k].detach().cpu().contiguous())
                            for k in keys}
                    with open(path, "xb", opener=lambda f, flags: os.open(f, flags, 0o600)) as f:
                        torch.save(data, f)
                    dev = torch.cuda.current_device()
                    uuid = getattr(torch.cuda.get_device_properties(dev), "uuid", None)
                    event("sample", "eager", m, layer=layer, file=path.name,
                          device=dev, uuid=str(uuid) if uuid is not None else None)
                except (OSError, RuntimeError) as exc:
                    event("error", "sample", m, detail=str(exc))
        return original(*args, **kwargs)
    return wrapped
