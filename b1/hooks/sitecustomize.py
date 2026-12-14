"""Load baseline tracing first. Do not initialize CUDA during interpreter startup."""
import os
import runpy
import traceback
from pathlib import Path

if os.getenv("B1_ENGINE_ROOT"):
    try:
        ns = runpy.run_path(str(Path(os.environ["B1_ENGINE_ROOT"])/"engine/sitecustomize.py"))
        if os.getenv("B1_P_PADDING")=="1":
            from prefill.dp_padding import install
            install(ns["PATCHES"])
            if os.getenv("B1_P_COLLECTIVES")=="1":
                from prefill.ep_collective_diag import install as observe_ep
                observe_ep(ns["PATCHES"])
        if os.getenv("B1_EP_PACK")=="1":
            from ep_dispatch import install as pack_ep
            pack_ep(ns["PATCHES"])
        if os.getenv("B1_EP_REDUCE")=="1":
            from ep_reduce import install as reduce_ep
            reduce_ep(ns["PATCHES"])
        if os.getenv("B1_EP_TIMING")=="1":
            from ep_timing import install as time_ep
            time_ep(ns["PATCHES"])
        if os.environ["MOE_LAYOUT"] == "pp2":
            # Identical host-side observation for baseline and candidate.
            ns["PATCHES"]["vllm.v1.worker.gpu.model_runner"] = [(
                "        else:\n            # For piecewise and eager mode, just call model().",
                "            from graph_events import record\n"
                "            record(batch_desc, input_batch)\n")]
            # Equal observation in all PP arms. Sample only actual mixed/eager passes.
            ns["PATCHES"]["vllm.v1.worker.gpu.model_runner"].append((
                "        self.kv_connector.finish_forward()",
                "        if not dummy_run and batch_desc.cg_mode != CUDAGraphMode.FULL:\n"
                "            from graph_events import mixed\n"
                "            mixed(batch_desc, input_batch)\n"))
            if os.getenv("B1_PP_READY")=="1":
                from pp_ready import install as install_ready
                install_ready(ns["PATCHES"])
        if os.getenv("B1_PP_TRANSPORT", "off") != "off":
            import transport
            transport.install()
        if os.getenv("B1_K", "off") != "off":
            import kernel
            if os.getenv("B1_K_COUNT") == "1":
                import kernel_counter
                kernel_counter.instrument(kernel)
            kernel.install()
    except BaseException:
        traceback.print_exc()
        os._exit(78)  # CPython would silently continue after a failed sitecustomize.
