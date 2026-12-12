"""Verify selected quantization configuration on the installed vLLM implementation."""
from pathlib import Path
import json
import sys

import torch
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig

cfg = CompressedTensorsConfig.from_config(json.loads((Path(sys.argv[1])/"config.json").read_text())["quantization_config"])
for name in ["model.layers.0.mlp.experts.0.gate_proj", "model.layers.47.mlp.experts.127.down_proj",
             "model.layers.0.mlp.gate","model.layers.0.self_attn.qkv_proj","lm_head"]:
    scheme = cfg.get_scheme_dict(torch.nn.Linear(1, 1), name)
    assert (scheme is not None) == (".mlp.experts." in name)
    if scheme:
        assert scheme["weights"].group_size == 128 and scheme["weights"].num_bits == 4
    print(name, scheme, flush=True)
