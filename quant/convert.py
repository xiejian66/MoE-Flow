"""CPU shard-streaming expert-only symmetric W4 conversion for Qwen3 MoE."""
import argparse
import hashlib
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32, unpack_from_int32

EXPERT = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight")
GROUP = 128


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def quantize(weight, method):
    assert weight.dtype == torch.bfloat16 and weight.shape[1] % GROUP == 0
    groups = weight.float().reshape(weight.shape[0], -1, GROUP)
    maxabs = groups.abs().amax(-1)
    if method == "absmax":
        scale = (maxabs / 7).to(torch.bfloat16)
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        q = torch.round(groups / scale.float().unsqueeze(-1)).clamp(-7, 7)
    else:
        # Include a scale covering the signed range as well as the absmax baseline.
        bound = torch.maximum(groups.amax(-1) / 7, groups.amin(-1) / -8)
        candidates = [maxabs / 7] + [bound * ratio for ratio in (1.0, .98, .96, .94, .90, .86, .80)]
        best_error = torch.full_like(bound, float("inf"))
        scale = torch.ones_like(bound, dtype=torch.bfloat16)
        for trial in candidates:
            trial = trial.to(torch.bfloat16)
            trial = torch.where(trial == 0, torch.ones_like(trial), trial)
            actual = trial.float().unsqueeze(-1)
            trial_q = torch.round(groups / actual).clamp(-8, 7)
            mse = (groups - trial_q * actual).square().mean(-1)
            better = mse < best_error
            best_error = torch.minimum(mse, best_error)
            scale = torch.where(better, trial, scale)
        q = torch.round(groups / scale.float().unsqueeze(-1)).clamp(-8, 7)
    q = q.to(torch.int8).view_as(weight)
    return pack_to_int32(q, 4), scale, q


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--first-layer", action="store_true")
    cli.add_argument("--method", choices=["absmax","mse"], default="absmax")
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(5001)
    src, dest = args.source, args.dest
    if dest.exists():
        raise FileExistsError(dest)
    stage = dest.with_name(dest.name + ".partial")
    stage.mkdir()
    config = json.loads((src / "config.json").read_text())
    original = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    shards = defaultdict(list)
    coverage = {}
    for key, shard in original.items():
        match = EXPERT.fullmatch(key)
        if args.first_layer and (not match or match[1] != "0"):
            continue
        shards[shard].append(key)
    updated = {}
    byte_total = 0
    errors = []
    coverage_count = 0
    for shard, names in sorted(shards.items()):
        batch = {}
        with safe_open(src / shard, framework="pt") as reader:
            for name in names:
                w = reader.get_tensor(name)
                match = EXPERT.fullmatch(name)
                if match:
                    packed, scales, q = quantize(w, args.method)
                    prefix = name.removesuffix(".weight")
                    batch[prefix + ".weight_packed"] = packed
                    batch[prefix + ".weight_scale"] = scales
                    batch[prefix + ".weight_shape"] = torch.tensor(list(w.shape), dtype=torch.int64)
                    coverage_count += 1
                    if args.first_layer:
                        restored = unpack_from_int32(packed, 4, w.shape)
                        assert torch.equal(q, restored)
                        deq = (restored.float().reshape(*scales.shape, GROUP) * scales.float().unsqueeze(-1)).reshape_as(w)
                        x = torch.randn(4, w.shape[1])
                        ref = x @ w.float().T
                        err = ((x @ deq.T - ref).norm() / ref.norm()).item()
                        assert torch.isfinite(torch.tensor(err))
                        errors.append({"tensor": name, "relative_l2_output": err, "weight_max_abs_error": (w.float()-deq).abs().max().item(), "weight_mse": (w.float()-deq).square().mean().item()})
                else:
                    batch[name] = w
        save_file(batch, stage / shard, metadata={"format":"pt"})
        updated.update(dict.fromkeys(batch, shard))
        byte_total += sum(t.numel()*t.element_size() for t in batch.values())
        coverage[shard] = {"source_tensors":len(names), "output_tensors": len(batch), "sha256": sha(stage/shard)}
        print(shard, coverage[shard], flush=True)
        del batch
    assert coverage_count == (1 if args.first_layer else config["num_hidden_layers"]) * config["num_experts"] * 3
    write_json(stage / "model.safetensors.index.json", {"metadata":{"total_size":byte_total},"weight_map":updated})
    if not args.first_layer:
        for path in src.iterdir():
            if path.is_file() and not path.name.endswith(".safetensors") and path.name not in {"config.json","model.safetensors.index.json"}:
                shutil.copy2(path, stage/path.name)
        config["quantization_config"] = {
            "quant_method":"compressed-tensors","format":"pack-quantized","quantization_status":"compressed",
            "config_groups":{"experts":{"targets":[r"re:.*\.mlp\.experts\..*"], "weights":{
                "num_bits":4, "type":"int","symmetric":True,"strategy":"group","group_size":128,"dynamic":False,
            }, "input_activations":None, "output_activations":None}},
            "ignore":[], "kv_cache_scheme":None}
        write_json(stage/"config.json", config)
    write_json(stage / "conversion.json", {"method":args.method,"quantized":coverage_count,"stored_bytes":byte_total,"shards":coverage,"first_layer_errors":errors})
    stage.rename(dest)
    print("complete", coverage_count, byte_total, flush=True)


if __name__ == "__main__":
    main()
