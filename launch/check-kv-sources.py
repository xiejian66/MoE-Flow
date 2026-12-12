"""Read installed vLLM scale handling and the W4 index on the GPU host without importing CUDA."""
import hashlib
from importlib.metadata import distribution
import json
from pathlib import Path
import re


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snippets(path):
    code=path.read_text(encoding="utf-8").splitlines()
    terms=re.compile(r"(?i)(?:\b_?[kv]_scale\b|calculate_kv_scales|\bkv_cache_scheme\b|"
                     r"\bset_default_quant_scales\b|\bkv_scale\b|\b_?k_scale_float\b)")
    lines={j for i,line in enumerate(code) if terms.search(line)
           for j in range(max(0,i-2),min(i+3,len(code)))}
    if lines:
        return dict(path=path.as_posix(),sha256=digest(path),
                    lines=[dict(n=i+1,text=code[i]) for i in sorted(lines)])


if __name__=="__main__":
    base=Path("/workspace/moe/high-concurrency-20261211")
    model=base/"qwen-experts-w4"
    index=model/"model.safetensors.index.json"
    config=model/"config.json"
    weights=json.loads(index.read_bytes())["weight_map"]
    q=json.loads(config.read_bytes()).get("quantization_config",{})
    candidates=sorted(k for k in weights if "scale" in k.lower() and
                      (".self_attn." in k or re.search(r"(k|v|kv)_scale",k)))
    pkg=distribution("vllm")
    root=Path(pkg.locate_file("vllm"))
    paths=[*list((root/"model_executor/layers/attention").glob("*.py")),
           root/"model_executor/layers/quantization/kv_cache.py",
           root/"model_executor/layers/quantization/compressed_tensors/compressed_tensors.py",
           root/"v1/attention/backends/triton_attn.py",
           root/"config/cache.py"]
    matched=[s for p in sorted(paths) if p.is_file() and (s:=snippets(p))]
    if not matched:
        raise RuntimeError("no installed scale definitions found")
    evidence=dict(version=pkg.version,root=root.as_posix(),config_sha256=digest(config),
                  index_sha256=digest(index),checkpoint_tensors=len(weights),
                  attention_scale_keys=candidates,kv_cache_scheme=q.get("kv_cache_scheme"),
                  quant_method=q.get("quant_method"),sources=matched)
    print(json.dumps(evidence,indent=2))
